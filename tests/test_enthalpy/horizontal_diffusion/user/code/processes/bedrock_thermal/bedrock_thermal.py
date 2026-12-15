#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
User module `bedrock_thermal`: 3D heat conduction in the bedrock under the ice.

The built-in `enthalpy` process has no bedrock: its base takes a prescribed
heat flux, `state.basal_heat_flux`. This module adds a rock layer from the
bed `topg` down to a flat bottom `depth` metres below the lowest bed point,
solves heat conduction in it, and couples it to the ice:

    top, under ice      T_rock = basal ice temperature      (Dirichlet,
                        relaxed over `coupling_time`, see `relax_top`)
    top, ice-free       T_rock = mean air temperature        (Dirichlet)
    bottom (flat)       k dT/dz = -G, geothermal flux        (Neumann)
    lateral edges       zero flux
    to the ice          basal_heat_flux = q_bed, the heat crossing the
                        sloped bed per unit horizontal area, from the energy
                        balance of the top half-cell (see `bed_flux`)

The ice side keeps the built-in basal treatment, so where the bed is
temperate the flux mismatch becomes basal melt (Stefan condition).

Rock temperature T obeys rho c dT/dt = div(k grad T): no advection, no
phase change. In the terrain-following coordinate zeta = (z - z_bot) / H,
H = topg - z_bot, the operator splits as in `enthalpy_hdiff`:

    div(K grad T) = (1/H) div(H K (grad T - S dT/dz))       (A) horizontal
                  - d/dz(K S . grad T)                      (B) mixed vertical
                  + d/dz(K (1 + |S|^2) dT/dz)               (C) vertical

(A) and (B) are explicit, (C) is implicit (tridiagonal), both in every
sub-step (see `step`).
`horizontal: False` drops (A) and (B) and the factor (1 + |S|^2): each
column then conducts heat only vertically, as in a 1D bedrock model.

Restart: if the state already holds a `T_rock` on the rock grid (loaded
with `load_ncdf` from a run on the same bed), it is kept instead of the
linear initial profile, and so is a saved `q_rock`; `spinup` then starts
from it.

Order: list it after `enthalpy`. Each update reads the ice temperature the
enthalpy update has just produced, advances the rock, and sets the flux the
ice uses in the next step (explicit coupling, lagged by one step).

State: `T_rock` (K) and `z_rock` (m) on (Nz, ny, nx), level 0 at the
bottom; `T_bed` (K), rock temperature at the bed, and `q_rock` (W m^-2),
the flux into the ice, on (ny, nx).

Precision: the rock is advanced in `T_rock_rel` = T - T_ref (K), relative to
the enthalpy reference temperature `processes.enthalpy.thermal.T_ref`
(E = c (T - T_ref) in the ice), and `T_rock` is derived from it for output.
In float32 the absolute temperatures (~300 K) hold only ~3e-5 K, and every
step rounds the whole field the same way while it barely changes: the rock
slowly lost heat it never passed on, a sink that grows as 1/dt (about 2% of
G at dt = 0.1 yr). Relative to T_ref the values are 4-8 times smaller and
so is the rounding, enough to bring that sink below 0.1% of G.
"""

import warnings
from typing import Tuple

import numpy as np
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf

from igm.processes.enthalpy.temperature import compute_pmp, compute_temperature
from igm.processes.iceflow.vertical.utils import compute_zeta

SPY = 31556926.0  # seconds per year, as in the built-in enthalpy solver

# ---------------------------------------------------------------------------
# IGM module interface
# ---------------------------------------------------------------------------


def initialize(cfg: DictConfig, state) -> None:
    """Build the rock grid and its initial temperature, optionally spun up."""
    cfg_r = cfg.processes.bedrock_thermal
    if "enthalpy" not in cfg.processes or not hasattr(state, "E"):
        raise ValueError(
            "bedrock_thermal couples to the `enthalpy` process: list it after "
            "`enthalpy` in the processes."
        )

    zeta = rock_levels(int(cfg_r.Nz), float(cfg_r.vert_spacing))
    z_bot = float(tf.reduce_min(state.topg)) - float(cfg_r.depth)
    state.z_rock = rock_elevation(zeta, state.topg, z_bot)

    k, _, G = _properties(cfg_r)
    T_top = top_temperature(cfg, state)
    T_ref = _T_ref(cfg)
    if _restarting(state):
        # Restart: keep the loaded rock temperature (and flux, if saved)
        _set_rock_temperature(
            state, tf.convert_to_tensor(state.T_rock, tf.float32) - T_ref, T_ref
        )
        if not _matches(state, "q_rock", state.topg.shape):
            state.q_rock = G * tf.ones_like(T_top)
        else:
            state.q_rock = tf.convert_to_tensor(state.q_rock, tf.float32)
    else:
        # Exact 1D steady state for each column: linear, gradient G / k
        _set_rock_temperature(
            state,
            (T_top - T_ref)[None] + (G / k) * (state.topg[None] - state.z_rock),
            T_ref,
        )
        state.q_rock = G * tf.ones_like(T_top)

    if cfg_r.spinup:
        spinup(cfg, state, T_top)

    _set_coupling(cfg, state)


def _matches(state, name: str, shape) -> bool:
    return hasattr(state, name) and tuple(getattr(state, name).shape) == tuple(shape)


def _restarting(state) -> bool:
    """A T_rock on the rock grid is already in the state, e.g. from load_ncdf."""
    return _matches(state, "T_rock", state.z_rock.shape)


def update(cfg: DictConfig, state) -> None:
    """Advance the rock by one step and pass the heat flux to the ice."""
    if hasattr(state, "logger"):
        state.logger.info(f"Update BEDROCK_THERMAL at time: {state.t.numpy()}")
    cfg_r = cfg.processes.bedrock_thermal
    dt_yr = float(state.dt)
    T_ref = _T_ref(cfg)
    # Relax in temperatures relative to T_ref: in K, rounding the top
    # temperature anew every step would accumulate (see the module docstring)
    T_top_rel = relax_top(
        rock_temperature_rel(state, T_ref)[-1],
        top_temperature(cfg, state) - T_ref,
        dt_yr,
        float(cfg_r.coupling_time),
        float(cfg_r.max_coupling_fraction),
    )
    step_rel(cfg, state, T_top_rel, dt_yr * SPY)
    check_finite(state, "T_rock_rel q_rock E", "bedrock_thermal")
    _set_coupling(cfg, state)


def finalize(cfg: DictConfig, state) -> None:
    pass


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _properties(cfg_r) -> Tuple[float, float, float]:
    """Conductivity k (W m^-1 K^-1), diffusivity kappa (m^2 s^-1), flux G."""
    k = float(cfg_r.conductivity)
    if cfg_r.diffusivity is not None:
        kappa = float(cfg_r.diffusivity)
    else:
        kappa = k / (float(cfg_r.density) * float(cfg_r.heat_capacity))
    return k, kappa, float(cfg_r.geothermal_flux)


def _T_ref(cfg: DictConfig) -> float:
    """Reference temperature (K) of the rock state: the enthalpy T_ref."""
    T_ref = OmegaConf.select(cfg, "processes.enthalpy.thermal.T_ref")
    return 223.15 if T_ref is None else float(T_ref)  # IGM's default


def rock_temperature_rel(state, T_ref: float) -> tf.Tensor:
    """
    The rock state T - T_ref (K). Rebuilt from `T_rock` if that was set from
    outside (initialisation, a test, a restart), so `T_rock` stays the field
    to set.
    """
    if getattr(state, "_T_rock_from_rel", None) is not state.T_rock:
        _set_rock_temperature(state, state.T_rock - T_ref, T_ref)
    return state.T_rock_rel


def _set_rock_temperature(state, T_rel: tf.Tensor, T_ref: float) -> None:
    state.T_rock_rel = T_rel
    state.T_rock = T_rel + T_ref
    state._T_rock_from_rel = state.T_rock


def top_temperature(cfg: DictConfig, state) -> tf.Tensor:
    """Dirichlet value at the top: basal ice temperature, or air temperature."""
    cfg_r = cfg.processes.bedrock_thermal
    thr = cfg.processes.iceflow.physics.thr_ice_thk
    T_pmp_ref = cfg.processes.enthalpy.thermal.T_pmp_ref

    E_pmp, _ = compute_pmp(cfg, state)
    T_ice, _ = compute_temperature(cfg, state, E_pmp)
    T_air = tf.reduce_mean(state.air_temp, axis=0) + cfg_r.surface_T_offset + T_pmp_ref
    return tf.where(state.thk > thr, T_ice[0], T_air)


def relax_top(
    T_now: tf.Tensor,
    T_target: tf.Tensor,
    dt_yr: float,
    tau_yr: float,
    max_fraction: float = 1.0,
) -> tf.Tensor:
    """Under-relaxed top temperature: follows the target over `tau_yr` years.

    The coupling is lagged by one step (Dirichlet to the rock, Neumann to the
    ice). Where the rock's top half-cell holds much more heat per kelvin than
    the ice's basal cell (thin ice), forcing the rock to a sudden jump of the
    basal ice temperature releases its stored heat into the ice in one step,
    which overshoots and flips the ice base back: a flicker. Relaxing the top
    temperature,

        T_top = T_now + theta (T_target - T_now),
        theta = min(1 - exp(-dt/tau), max_fraction),

    releases that heat over several steps instead. What decides stability is
    the fraction theta moved per step, not tau alone: the heat handed to the
    ice in one step, ~ C_rock theta dT, must stay below what its basal cell
    absorbs, ~ C_ice dT, i.e. theta <~ C_ice / C_rock (~1/8 under 60 m of ice
    on the default grids). A fixed tau gives a theta that grows with dt
    (0.04 at dt = 0.4 yr but 0.63 at dt = 10 yr for tau = 10 yr, which
    flickers), so `max_fraction` caps it: for long steps the lag becomes
    dt / max_fraction instead of tau.

    Energy stays conserved, since the ice receives what the rock gives up
    (see `bed_flux`), one step later: with a varying dt the two differ by the
    flux of the one step in transit, which does not accumulate. Steady states
    do not depend on tau or the cap; continuity of temperature at the bed
    holds after the lag.
    tau = 0: no relaxation (and no cap).
    """
    if tau_yr <= 0.0:
        return T_target
    theta = 1.0 - float(np.exp(-max(dt_yr, 0.0) / tau_yr))
    theta = min(theta, float(max_fraction))
    return T_now + theta * (T_target - T_now)


def step(cfg: DictConfig, state, T_top: tf.Tensor, dt_s: float) -> None:
    """One time step dt_s (s) with top temperature T_top (K); see `step_rel`."""
    step_rel(cfg, state, T_top - _T_ref(cfg), dt_s)


def step_rel(cfg: DictConfig, state, T_top: tf.Tensor, dt_s: float) -> None:
    """
    One time step dt_s (s), in sub-steps that each do explicit (A)+(B), then
    implicit (C); then the flux through the bed, `state.q_rock` (W m^-2), the
    mean over the sub-steps.

    The implicit (C) solve runs in every sub-step, not once at the end: (C)
    holds the K |S|^2 d2T/dz2 part of the operator, which damps the growth
    the explicit mixed terms (A)+(B) allow along the layers. With (C) once
    per step, that growth compounds over the sub-steps while (C) damps only
    algebraically, which blew up long steps (spin-up) on thin top layers.
    Per sub-step, explicit growth stays below the implicit damping for any
    sub-step that the explicit terms alone allow.

    Works on T - T_ref (see the module docstring): T_top is relative too.
    Conduction is linear, so only the stored values change, not the physics.
    """
    if dt_s <= 0.0:  # the time process can hand out a zero step
        return
    cfg_r = cfg.processes.bedrock_thermal
    T_ref = _T_ref(cfg)
    T = rock_temperature_rel(state, T_ref)
    k, kappa, G = _properties(cfg_r)
    rho_c = k / kappa
    horizontal = bool(cfg_r.horizontal)
    dx = state.dx

    if horizontal:
        geo = rock_geometry(state.z_rock, dx)
        Sx_f, Sy_f, Sx, Sy = geo["Sx_f"], geo["Sy_f"], geo["Sx"], geo["Sy"]
        H, below_top, factor = geo["H"], geo["below_top"], geo["factor"]
        n_sub, r = stable_substeps(geo["slope_over_dz"], float(dx), dt_s, kappa)
        if n_sub > cfg_r.max_substeps:
            warnings.warn(
                f"Bedrock horizontal diffusion: diffusion number {r:.2f} would "
                f"need {n_sub} sub-steps; capped at {cfg_r.max_substeps}."
            )
            n_sub = int(cfg_r.max_substeps)
    else:
        n_sub = 1
        factor = tf.ones_like(state.z_rock[1:])

    dt_sub = tf.constant(dt_s / n_sub, dtype=T.dtype)
    q_bed = tf.zeros_like(T[-1])
    for _ in range(n_sub):
        T_top_old = T[-1]
        lateral_top = tf.zeros_like(T_top_old)
        if horizontal:
            tend = compute_horizontal_diffusion(
                T, state.z_rock, H, Sx_f, Sy_f, Sx, Sy, dx, kappa, dt_sub
            )
            T = T + dt_sub * tend * below_top
            lateral_top = tend[-1]
        T = solve_vertical(T, state.z_rock, kappa * factor, T_top, G / rho_c, dt_sub)
        q_bed = q_bed + bed_flux(
            T, state.z_rock, kappa * factor[-1], T_top_old, lateral_top, dt_sub, rho_c,
        ) / n_sub
    _set_rock_temperature(state, T, T_ref)
    state.q_rock = q_bed


def spinup(cfg: DictConfig, state, T_top: tf.Tensor) -> None:
    """Integrate with fixed top temperature until steady (or spinup_years)."""
    cfg_r = cfg.processes.bedrock_thermal
    dt_yr = float(cfg_r.spinup_dt)
    n_max = int(np.ceil(float(cfg_r.spinup_years) / dt_yr))
    change = np.inf
    for i in range(n_max):
        T_old = rock_temperature_rel(state, _T_ref(cfg))
        step(cfg, state, T_top, dt_yr * SPY)
        check_finite(state, "T_rock q_rock", f"bedrock_thermal spin-up, step {i + 1}")
        change = float(tf.reduce_max(tf.abs(state.T_rock_rel - T_old))) / dt_yr
        if change < cfg_r.spinup_tol:
            break
    if hasattr(state, "logger"):
        state.logger.info(
            f"bedrock_thermal spin-up: {(i + 1) * dt_yr:.0f} years, "
            f"last change {change:.2e} K/yr"
        )


def check_finite(state, names: str, where: str) -> None:
    """
    Stop the run if a field holds NaN or Inf: a blown-up run otherwise keeps
    going until the wall time, writing NaN.
    """
    for name in names.split():
        field = getattr(state, name, None)  # absent: nothing to check
        if field is not None and not bool(tf.reduce_all(tf.math.is_finite(field))):
            t = float(state.t) if hasattr(state, "t") else float("nan")
            raise FloatingPointError(
                f"{where}: non-finite values in state.{name} at t = {t:.2f} yr"
            )


def _set_coupling(cfg: DictConfig, state) -> None:
    """Heat flux from the rock into the ice, and the bed temperature."""
    state.basal_heat_flux = state.q_rock
    state.T_bed = state.T_rock[-1]


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def rock_levels(Nz: int, vert_spacing: float) -> tf.Tensor:
    """Levels zeta in [0, 1], 0 at the bottom, refined towards the bed (1)."""
    zeta_down = compute_zeta(Nz, 1.0 / vert_spacing)  # refined at 0
    return 1.0 - tf.reverse(zeta_down, axis=[0])


def rock_elevation(zeta: tf.Tensor, topg: tf.Tensor, z_bot: float) -> tf.Tensor:
    """Elevation (m) of the rock nodes (Nz, ny, nx): flat bottom, top at topg."""
    zeta = tf.cast(zeta, topg.dtype)[:, None, None]
    return z_bot + zeta * (topg[None] - z_bot)


# Geometry of the rock grid, which depends on z_rock only. The bed (topg) and
# so z_rock are fixed, so this is computed once and reused every step.
_geometry_cache: dict = {}


def rock_geometry(z: tf.Tensor, dx) -> dict:
    """
    Fixed geometry of the rock grid for `step`: layer slopes on faces and
    nodes, column height H, mask of the nodes below the top, the factor
    (1 + |S|^2) of term (C), and max |S| / dz, which sets the sub-steps.

    Cached for the last z seen (the same tensor object, and dx); a new z_rock,
    e.g. another state, is recomputed.
    """
    c = _geometry_cache
    if c.get("z") is z and c.get("dx") == float(dx):
        return dict(c)
    Sx_f, Sy_f, Sx, Sy = layer_slopes(z, dx)
    dz_c = (z[2:] - z[:-2]) / 2.0
    dz_loc = tf.concat([dz_c[:1], dz_c, dz_c[-1:]], axis=0)
    c.clear()
    c.update(
        z=z,
        dx=float(dx),
        Sx_f=Sx_f,
        Sy_f=Sy_f,
        Sx=Sx,
        Sy=Sy,
        H=z[-1] - z[0],
        below_top=tf.concat([tf.ones_like(z[:-1]), tf.zeros_like(z[:1])], 0),
        factor=vertical_factor(Sx, Sy),
        slope_over_dz=float(tf.reduce_max(tf.sqrt(Sx * Sx + Sy * Sy) / dz_loc)),
    )
    return dict(c)


def _div_x(F, dx):
    F = tf.pad(F, [[0, 0], [0, 0], [1, 1]])
    return (F[..., 1:] - F[..., :-1]) / dx


def _div_y(F, dx):
    F = tf.pad(F, [[0, 0], [1, 1], [0, 0]])
    return (F[..., 1:, :] - F[..., :-1, :]) / dx


def _node_x(F):
    """Average x-face values onto nodes (one face at the domain edges)."""
    Fp = tf.pad(F, [[0, 0], [0, 0], [1, 1]])
    n = tf.pad(tf.ones_like(F[:1, :1]), [[0, 0], [0, 0], [1, 1]])
    n = n[..., 1:] + n[..., :-1]
    return (Fp[..., 1:] + Fp[..., :-1]) / n


def _node_y(F):
    Fp = tf.pad(F, [[0, 0], [1, 1], [0, 0]])
    n = tf.pad(tf.ones_like(F[:1, :, :1]), [[0, 0], [1, 1], [0, 0]])
    n = n[:, 1:] + n[:, :-1]
    return (Fp[:, 1:] + Fp[:, :-1]) / n


@tf.function
def layer_slopes(z: tf.Tensor, dx: tf.Tensor) -> Tuple[tf.Tensor, ...]:
    """Slopes of the coordinate surfaces on x/y faces and on nodes."""
    Sx_f = (z[:, :, 1:] - z[:, :, :-1]) / dx
    Sy_f = (z[:, 1:, :] - z[:, :-1, :]) / dx
    return Sx_f, Sy_f, _node_x(Sx_f), _node_y(Sy_f)


@tf.function
def vertical_factor(Sx: tf.Tensor, Sy: tf.Tensor) -> tf.Tensor:
    """Factor (1 + |S|^2) on layer interfaces (Nz-1, ny, nx), term (C)."""
    S2 = Sx * Sx + Sy * Sy
    return 1.0 + 0.5 * (S2[1:] + S2[:-1])


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@tf.function
def compute_horizontal_diffusion(
    T: tf.Tensor,
    z: tf.Tensor,
    H: tf.Tensor,
    Sx_f: tf.Tensor,
    Sy_f: tf.Tensor,
    Sx: tf.Tensor,
    Sy: tf.Tensor,
    dx: tf.Tensor,
    kappa: float,
    taper_dt: tf.Tensor,
) -> tf.Tensor:
    """
    Explicit tendency of terms (A) and (B), in K s^-1.

    Also returned at the top node, whose temperature is set by the Dirichlet
    condition: there it is the heat the top half-cell gains from (A) through
    its sides and from (B) through its lower face, which `bed_flux` passes on
    to the ice. At the flat bottom S = 0, so only the along-layer part of (A)
    acts there.
    """
    dz_c = tf.maximum(z[2:] - z[:-2], 1e-3)
    Tz = tf.concat(
        [
            (T[1:2] - T[0:1]) / tf.maximum(z[1:2] - z[0:1], 1e-3),
            (T[2:] - T[:-2]) / dz_c,
            (T[-1:] - T[-2:-1]) / tf.maximum(z[-1:] - z[-2:-1], 1e-3),
        ],
        axis=0,
    )

    # Safety taper of the explicit slope terms (inactive with enough sub-steps)
    dz_loc = tf.maximum(tf.concat([dz_c[:1], dz_c, dz_c[-1:]], axis=0) / 2.0, 1e-3)
    r_c = 4.0 * kappa * taper_dt * tf.sqrt(Sx * Sx + Sy * Sy) / (dx * dz_loc)
    taper = tf.minimum(1.0, 0.5 / tf.maximum(r_c, 1e-12))
    tx = tf.minimum(taper[:, :, 1:], taper[:, :, :-1])
    ty = tf.minimum(taper[:, 1:, :], taper[:, :-1, :])

    Hx = 0.5 * (H[:, 1:] + H[:, :-1])
    Hy = 0.5 * (H[1:, :] + H[:-1, :])
    dTdx_f = (T[:, :, 1:] - T[:, :, :-1]) / dx
    dTdy_f = (T[:, 1:, :] - T[:, :-1, :]) / dx
    Tzx = 0.5 * (Tz[:, :, 1:] + Tz[:, :, :-1])
    Tzy = 0.5 * (Tz[:, 1:, :] + Tz[:, :-1, :])

    # (A)
    Fx = Hx * kappa * (dTdx_f - tx * Sx_f * Tzx)
    Fy = Hy * kappa * (dTdy_f - ty * Sy_f * Tzy)
    tend = (_div_x(Fx, dx) + _div_y(Fy, dx)) / H[None]

    # (B)
    Gn = -kappa * taper * (Sx * _node_x(dTdx_f) + Sy * _node_y(dTdy_f))
    G_half = 0.5 * (Gn[1:] + Gn[:-1])
    dGdz = (G_half[1:] - G_half[:-1]) / tf.maximum(0.5 * dz_c, 1e-3)
    # Half-cells at the bottom (S = 0, so no mixed flux through it) and at
    # the bed: what leaves a neighbour arrives. The top half-cell keeps the
    # mixed flux it gets from below; its mixed flux through the bed, -Gn[-1],
    # is not taken out here, since it is part of the heat that crosses the
    # bed and `bed_flux` passes it to the ice with the rest
    dz_bot = tf.maximum(z[1:2] - z[0:1], 1e-3)
    dz_top = tf.maximum(z[-1:] - z[-2:-1], 1e-3)
    dGdz_bot = G_half[:1] / (0.5 * dz_bot)
    dGdz_top = -G_half[-1:] / (0.5 * dz_top)
    return tend + tf.concat([dGdz_bot, dGdz, dGdz_top], axis=0)


@tf.function
def solve_vertical(
    T: tf.Tensor,
    z: tf.Tensor,
    K_half: tf.Tensor,
    T_top: tf.Tensor,
    flux_bot: float,
    dt: tf.Tensor,
) -> tf.Tensor:
    """
    Backward-Euler finite-volume step of term (C) in every column.

    Args:
        T, z: Temperature (K) and node elevation (m) (Nz, ny, nx).
        K_half: Vertical diffusivity on interfaces (m^2 s^-1) (Nz-1, ny, nx).
        T_top: Dirichlet temperature of the top node (K) (ny, nx).
        flux_bot: Upward flux through the bottom, G / (rho c) (K m s^-1).
        dt: Time step (s).
    """
    dz = z[1:] - z[:-1]
    a = K_half / dz  # conductance of each interface
    V = tf.concat([0.5 * dz[:1], 0.5 * (dz[1:] + dz[:-1]), tf.zeros_like(dz[:1])], 0)
    zero = tf.zeros_like(T[:1])
    a_below = tf.concat([zero, a], 0)  # interface under each node
    a_above = tf.concat([a, zero], 0)  # interface over each node
    is_top = tf.concat([tf.zeros_like(T[:-1]), tf.ones_like(T[:1])], 0)

    main = (V / dt + a_below + a_above) * (1.0 - is_top) + is_top
    sub = -a_below * (1.0 - is_top)
    sup = -a_above
    bottom = tf.concat([tf.ones_like(T[:1]), tf.zeros_like(T[1:])], 0)
    rhs = (V / dt * T + bottom * flux_bot) * (1.0 - is_top) + is_top * T_top[None]

    # Columns as the batch: (ny, nx, Nz); compact format [super, main, sub]
    perm = [1, 2, 0]
    diags = tf.stack(
        [tf.transpose(sup, perm), tf.transpose(main, perm), tf.transpose(sub, perm)],
        axis=-2,
    )
    sol = tf.linalg.tridiagonal_solve(diags, tf.transpose(rhs, perm), diagonals_format="compact")
    return tf.transpose(sol, [2, 0, 1])


@tf.function
def top_heat_flux(T: tf.Tensor, z: tf.Tensor, k: float) -> tf.Tensor:
    """Conductive flux (W m^-2) between the two top nodes: q_bed in steady 1D."""
    return k * (T[-2] - T[-1]) / tf.maximum(z[-1] - z[-2], 1e-3)


@tf.function
def bed_flux(
    T: tf.Tensor,
    z: tf.Tensor,
    K_top: tf.Tensor,
    T_top_old: tf.Tensor,
    lateral_top: tf.Tensor,
    dt: tf.Tensor,
    rho_c: float,
) -> tf.Tensor:
    """
    Heat flux (W m^-2) leaving the rock through the bed, into the ice.

    Energy balance of the top half-cell (thickness dz/2), whose temperature
    the Dirichlet condition sets from outside:

        q_bed = F_below + rho c (dz/2) (lateral - dT_top/dt)

    F_below is the (C) flux the implicit solve passes through the face under
    the half-cell, `lateral` its gain from (A) through its sides and from (B)
    through that face. Whatever enters the half-cell and is not stored
    leaves through the bed, so the rock loses exactly q_bed. It is the heat
    crossing the sloped bed per unit horizontal area,

        q_bed = -k dT/dz + k grad_h T . grad b
              = -k (1 + |S|^2) dT/dz + k S . grad_zeta T     (b = topg)

    at the bed to second order: the (C) and (B) parts, so horizontal
    conduction in the rock is included. F_below alone in steady 1D.
    The ice must take it as the whole flux through its base (see
    `enthalpy_hdiff`, which removes the part its own (B) term carries).

    Args:
        T, z: Temperature (K) and elevation (m) after the step (Nz, ny, nx).
        K_top: Vertical diffusivity of the top interface (m^2 s^-1) (ny, nx).
        T_top_old: Top temperature before the step (K) (ny, nx).
        lateral_top: Mean (A)+(B) tendency at the top node (K s^-1) (ny, nx).
        dt: Time step (s).
        rho_c: Volumetric heat capacity (J m^-3 K^-1).
    """
    dz = tf.maximum(z[-1] - z[-2], 1e-3)
    F_below = K_top * (T[-2] - T[-1]) / dz
    return rho_c * (F_below + 0.5 * dz * (lateral_top - (T[-1] - T_top_old) / dt))


def stable_substeps(
    slope_over_dz: float, dx: float, dt_s: float, kappa: float
) -> Tuple[int, float]:
    """
    Sub-steps so that 4 K dt / dx^2 <= 0.9 and the slope terms need no taper
    (4 K dt |S| / (dx dz) <= 0.5); `slope_over_dz` is max |S| / dz from
    `rock_geometry`.
    """
    r = 4.0 * kappa * dt_s / (dx * dx)
    r_c = 4.0 * kappa * dt_s * slope_over_dz / dx
    n = max(r / 0.9, r_c / 0.5)
    return max(1, int(np.ceil(n))), r
