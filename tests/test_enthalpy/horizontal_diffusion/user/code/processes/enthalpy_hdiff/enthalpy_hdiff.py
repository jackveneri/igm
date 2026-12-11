#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
User module `enthalpy_hdiff`: horizontal diffusion for the built-in `enthalpy`.

Aschwanden et al. (2012), and the built-in `enthalpy` process, neglect
horizontal diffusion. This add-on supplies it. Here the full 3D diffusion
operator div(K grad E), written in Cartesian (x, y, z), is transformed to the
terrain-following coordinate zeta = (z - b) / H. With S = grad_zeta(z_k) the
slope of the coordinate surface z_k = b + zeta_k H and grad = grad at
constant zeta, the conservative form reads

    div(K grad E) = (1/H) div(H K (grad E - S dE/dz))       (A) horizontal
                  - d/dz(K S . grad E)                      (B) mixed vertical
                  + d/dz(K (1 + |S|^2) dE/dz)               (C) vertical

Terms (A) and (B) are integrated explicitly (sub-cycled for stability);
term (C) is the built-in implicit vertical diffusion with the diffusivity
scaled by (1 + |S|^2) (see `compute_vertical_diffusivity_factor`).

Fluxes through faces shared with ice-free cells are zero, so the scheme
conserves the column-integrated enthalpy sum_ij H_ij E_kij of the ice on
every layer for term (A).

How it plugs in
---------------
The built-in solver has no hook for this, so the module follows the
"Overriding a module" pattern of the IGM user-module docs
(https://igm-model.org/latest/modules/user_modules/): `initialize` replaces
two functions *where they are called* inside the built-in enthalpy solver,

* `update_vertical` in `igm.processes.enthalpy.solver.solver`: runs (A)+(B)
  between horizontal advection and the implicit vertical solve, then the
  built-in vertical solve;
* `compute_diffusivity` in `igm.processes.enthalpy.solver.vertical.vertical`:
  multiplies the vertical diffusivity by (1 + |S|^2) for term (C), during
  that vertical solve only;
* `compute_bc` and `compute_basal_melt_rate` in the same module: the basal
  heat flux q (geothermal or `bedrock_thermal`, plus friction) is the whole
  heat crossing the bed per unit horizontal area. Two of its parts reach the
  ice on their own: the vertical part through the imposed gradient, and the
  mixed part F_B = k S . grad E / c that term (B) carries from the base node
  into the first ice layer (`state.basal_mixed_flux`). So the gradient is
  set to (q - F_B) / (1 + |S_b|^2) (the scaled diffusivity multiplies it
  back by 1 + |S_b|^2), and the melt balance uses q - F_B, with its ice-side
  flux multiplied by 1 + |S_b|^2: the ice receives exactly q.

`update` has nothing left to do, so the module's place in the process list
does not matter. `finalize` restores the built-in functions.

Usage, in the experiment's params.yaml:

    defaults:
      - /user/conf/processes@processes: enthalpy_hdiff
      - override /processes:
        - iceflow
        - enthalpy
        - enthalpy_hdiff
        - ...

Parameters: `processes.enthalpy_hdiff.slope_correction`, `max_substeps`
(see `user/conf/processes/enthalpy_hdiff.yaml`).
"""

import importlib
import warnings
from typing import Optional, Tuple

import tensorflow as tf
from omegaconf import DictConfig

SPY = 31556926.0  # seconds per year, as in the built-in enthalpy solver

# Modules where the hooked functions are *called* (the docs' warning on
# overrides). Loaded by path: the packages re-export names that would
# shadow these submodules as attributes.
_SOLVER = "igm.processes.enthalpy.solver.solver"
_VERTICAL = "igm.processes.enthalpy.solver.vertical.vertical"

_builtin = {}  # original functions, saved by `initialize`
# Set only during the vertical solve: the factor (1 + |S|^2), and the mixed
# basal flux F_B (W m^-2) with its gradient equivalent (c / k) F_B
_K_scale: Optional[tf.Tensor] = None
_F_mixed: Optional[tf.Tensor] = None
_dEdz_mixed: Optional[tf.Tensor] = None

# ---------------------------------------------------------------------------
# IGM module interface
# ---------------------------------------------------------------------------


def initialize(cfg: DictConfig, state) -> None:
    """Hook the horizontal diffusion into the built-in enthalpy solver."""
    if "enthalpy" not in cfg.processes:
        raise ValueError(
            "enthalpy_hdiff adds horizontal diffusion to the `enthalpy` process; "
            "list `enthalpy` in the processes too."
        )
    solver = importlib.import_module(_SOLVER)
    vertical = importlib.import_module(_VERTICAL)
    if not _builtin:
        _builtin["update_vertical"] = solver.update_vertical
        for name in _VERTICAL_HOOKS:
            _builtin[name] = getattr(vertical, name)
    solver.update_vertical = _update_vertical
    for name, hook in _VERTICAL_HOOKS.items():
        setattr(vertical, name, hook)


def update(cfg: DictConfig, state) -> None:
    """Nothing to do: the work runs inside the `enthalpy` update (see hooks)."""
    pass


def finalize(cfg: DictConfig, state) -> None:
    """Restore the built-in enthalpy solver functions."""
    if _builtin:
        importlib.import_module(_SOLVER).update_vertical = _builtin["update_vertical"]
        vertical = importlib.import_module(_VERTICAL)
        for name in _VERTICAL_HOOKS:
            setattr(vertical, name, _builtin[name])


# ---------------------------------------------------------------------------
# Hooks into the built-in enthalpy solver
# ---------------------------------------------------------------------------


def _update_vertical(
    cfg, state, strain_heat, friction_heat, E_pmp, E_s, ocean, E_shelf
) -> None:
    """
    Horizontal diffusion, then the built-in vertical solve with (1 + |S|^2)
    and the basal flux less the mixed part (B) already brought in.
    """
    global _K_scale, _F_mixed, _dEdz_mixed
    _K_scale = update_horizontal_diffusion(cfg, state, E_pmp)
    F_mixed = getattr(state, "basal_mixed_flux", None)
    if _K_scale is not None and F_mixed is not None:
        # No basal heat flux under floating ice: none to split there
        _F_mixed = tf.where(ocean, 0.0, F_mixed) if ocean is not None else F_mixed
        cfg_thermal = cfg.processes.enthalpy.thermal
        _dEdz_mixed = (cfg_thermal.c_ice / cfg_thermal.k_ice) * _F_mixed
    try:
        _builtin["update_vertical"](
            cfg, state, strain_heat, friction_heat, E_pmp, E_s, ocean, E_shelf
        )
    finally:
        _K_scale = _F_mixed = _dEdz_mixed = None
    check_finite(state, "E", "enthalpy_hdiff")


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


def _compute_diffusivity(*args, **kwargs) -> tf.Tensor:
    """Built-in vertical diffusivity, scaled by (1 + |S|^2) if set."""
    K = _builtin["compute_diffusivity"](*args, **kwargs)
    return K if _K_scale is None else K * _K_scale


def _compute_bc(E, E_pmp, E_s, h_water_till, dEdz_dry):
    """
    Built-in basal BC; the Neumann gradient for q - F_B (dEdz_dry is
    -(c/k) q), divided by (1 + |S_b|^2).
    """
    if _dEdz_mixed is not None:
        dEdz_dry = dEdz_dry + _dEdz_mixed
    if _K_scale is not None:
        dEdz_dry = dEdz_dry / _K_scale[0]
    return _builtin["compute_bc"](E, E_pmp, E_s, h_water_till, dEdz_dry)


def _compute_basal_melt_rate(E, E_pmp, E_s, h_water_till, q_basal, k_ice, *args):
    """
    Built-in melt balance for q - F_B; the ice-side flux with the scaled
    diffusivity.
    """
    if _F_mixed is not None:
        q_basal = q_basal - _F_mixed
    if _K_scale is not None:
        k_ice = k_ice * _K_scale[0]
    return _builtin["compute_basal_melt_rate"](
        E, E_pmp, E_s, h_water_till, q_basal, k_ice, *args
    )


# Functions replaced inside the built-in vertical solver module
_VERTICAL_HOOKS = {
    "compute_diffusivity": _compute_diffusivity,
    "compute_bc": _compute_bc,
    "compute_basal_melt_rate": _compute_basal_melt_rate,
}


def update_horizontal_diffusion(
    cfg: DictConfig, state, E_pmp: tf.Tensor
) -> Optional[tf.Tensor]:
    """
    Update enthalpy field for horizontal diffusion over a time step.

    Integrates terms (A) and (B) explicitly, with as many sub-steps as
    needed for stability.

    Updates state.E (J kg^-1) and state.basal_mixed_flux (W m^-2), the heat
    term (B) brings from the base node into the first ice layer, averaged
    over the step (zero without slope correction): part of the basal heat
    flux, which the hooked basal BC and melt balance take off.

    Returns:
        Factor (1 + |S|^2) for the implicit vertical diffusivity on layer
        interfaces (nz-1, ny, nx), or None if no slope correction applies.
    """
    cfg_hd = cfg.processes.enthalpy_hdiff
    cfg_thermal = cfg.processes.enthalpy.thermal
    cfg_physics = cfg.processes.iceflow.physics
    kappa = cfg_thermal.k_ice / (cfg_physics.ice_density * cfg_thermal.c_ice)
    K_ratio = cfg_thermal.K_ratio
    thr = cfg_physics.thr_ice_thk
    slope_correction = bool(cfg_hd.slope_correction)

    usurf = state.usurf if hasattr(state, "usurf") else state.topg + state.thk
    zeta = state.iceflow.discr_v.enthalpy.zeta
    dx = state.dx
    z, Sx_f, Sy_f, Sx, Sy, ice = compute_layer_geometry(
        zeta, state.thk, usurf, dx, thr
    )

    dt_s = float(state.dt) * SPY
    n_sub, r = stable_substeps(state.E, E_pmp, ice, float(dx), dt_s, kappa, K_ratio)
    if n_sub > cfg_hd.max_substeps:
        warnings.warn(
            f"Horizontal enthalpy diffusion: diffusion number {r:.2f} would need "
            f"{n_sub} sub-steps; capped at {cfg_hd.max_substeps}, which may be "
            "unstable. Reduce the time step or increase max_substeps."
        )
        n_sub = int(cfg_hd.max_substeps)

    dt_sub = tf.constant(dt_s / n_sub, dtype=state.E.dtype)
    F_base = tf.zeros_like(state.thk)
    for _ in range(n_sub):
        tend, F = compute_horizontal_diffusion(
            state.E, E_pmp, z, state.thk, Sx_f, Sy_f, Sx, Sy, ice,
            dx, kappa, K_ratio, thr, slope_correction, dt_sub, True,
        )
        state.E = state.E + dt_sub * tend
        F_base = F_base + F / n_sub
    state.basal_mixed_flux = cfg_physics.ice_density * F_base

    if not slope_correction:
        return None
    ice_f = tf.cast(ice, Sx.dtype)[None, ...]
    return compute_vertical_diffusivity_factor(Sx * ice_f, Sy * ice_f)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _ice_faces(ice: tf.Tensor, dtype: tf.DType) -> Tuple[tf.Tensor, tf.Tensor]:
    """Masks of x- and y-faces with ice on both sides."""
    mx = tf.cast(ice[:, 1:] & ice[:, :-1], dtype)
    my = tf.cast(ice[1:, :] & ice[:-1, :], dtype)
    return mx, my


def _div_x(F: tf.Tensor, dx: tf.Tensor) -> tf.Tensor:
    """Divergence of x-face fluxes (..., ny, nx-1) with zero flux at domain edges."""
    F = tf.pad(F, [[0, 0], [0, 0], [1, 1]])
    return (F[..., 1:] - F[..., :-1]) / dx


def _div_y(F: tf.Tensor, dx: tf.Tensor) -> tf.Tensor:
    """Divergence of y-face fluxes (..., ny-1, nx) with zero flux at domain edges."""
    F = tf.pad(F, [[0, 0], [1, 1], [0, 0]])
    return (F[..., 1:, :] - F[..., :-1, :]) / dx


def _face_to_node_x(F: tf.Tensor, m: tf.Tensor) -> tf.Tensor:
    """Average valid x-face values (masked by m) onto nodes."""
    Fp = tf.pad(F * m, [[0, 0], [0, 0], [1, 1]])
    mp = tf.pad(m, [[0, 0], [1, 1]])
    n = tf.maximum(mp[:, 1:] + mp[:, :-1], 1.0)
    return (Fp[..., 1:] + Fp[..., :-1]) / n


def _face_to_node_y(F: tf.Tensor, m: tf.Tensor) -> tf.Tensor:
    """Average valid y-face values (masked by m) onto nodes."""
    Fp = tf.pad(F * m, [[0, 0], [1, 1], [0, 0]])
    mp = tf.pad(m, [[1, 1], [0, 0]])
    n = tf.maximum(mp[1:, :] + mp[:-1, :], 1.0)
    return (Fp[..., 1:, :] + Fp[..., :-1, :]) / n


@tf.function
def compute_layer_geometry(
    zeta: tf.Tensor,
    thk: tf.Tensor,
    usurf: tf.Tensor,
    dx: tf.Tensor,
    thr_ice_thk: float,
) -> Tuple[tf.Tensor, ...]:
    """
    Geometry of the terrain-following layers.

    Args:
        zeta: Enthalpy levels, 0 at the base and 1 at the surface (nz,).
        thk: Ice thickness (m) (ny, nx).
        usurf: Ice surface elevation (m) (ny, nx).
        dx: Horizontal grid spacing (m).
        thr_ice_thk: Thickness below which a cell is ice-free (m).

    Returns:
        z: Elevation of the enthalpy nodes (m) (nz, ny, nx).
        Sx_f, Sy_f: Layer slopes on x/y faces (-) (nz, ny, nx-1) / (nz, ny-1, nx).
        Sx, Sy: Layer slopes on nodes (-) (nz, ny, nx).
        ice: Ice mask (bool) (ny, nx).
    """
    ice = thk > thr_ice_thk
    mx, my = _ice_faces(ice, thk.dtype)
    base = usurf - thk
    z = base[None, ...] + tf.cast(zeta, thk.dtype)[:, None, None] * thk[None, ...]
    Sx_f = (z[:, :, 1:] - z[:, :, :-1]) / dx * mx
    Sy_f = (z[:, 1:, :] - z[:, :-1, :]) / dx * my
    Sx = _face_to_node_x(Sx_f, mx)
    Sy = _face_to_node_y(Sy_f, my)
    return z, Sx_f, Sy_f, Sx, Sy, ice


@tf.function
def compute_vertical_diffusivity_factor(Sx: tf.Tensor, Sy: tf.Tensor) -> tf.Tensor:
    """Factor (1 + |S|^2) on layer interfaces (nz-1, ny, nx), term (C)."""
    S2 = Sx * Sx + Sy * Sy
    return 1.0 + 0.5 * (S2[1:] + S2[:-1])


@tf.function
def compute_horizontal_diffusion(
    E: tf.Tensor,
    E_pmp: tf.Tensor,
    z: tf.Tensor,
    thk: tf.Tensor,
    Sx_f: tf.Tensor,
    Sy_f: tf.Tensor,
    Sx: tf.Tensor,
    Sy: tf.Tensor,
    ice: tf.Tensor,
    dx: tf.Tensor,
    kappa: float,
    K_ratio: float,
    thr_ice_thk: float,
    slope_correction: bool,
    taper_dt: tf.Tensor,
    return_base_flux: bool = False,
):
    """
    Explicit tendency of terms (A) and (B), in J kg^-1 s^-1.

    Args:
        E, E_pmp: Enthalpy and its pressure-melting value (J kg^-1) (nz, ny, nx).
        z, Sx_f, Sy_f, Sx, Sy, ice: Output of `compute_layer_geometry`.
        dx: Horizontal grid spacing (m).
        kappa: Cold-ice diffusivity k / (rho c) (m^2 s^-1).
        K_ratio: Temperate-to-cold diffusivity ratio (-).
        thr_ice_thk: Ice thickness threshold (m).
        slope_correction: Include the slope terms (False: diffusion along layers).
        taper_dt: Sub-step (s) used to taper the explicit slope terms for stability.
        return_base_flux: Also return the upward (B) flux through the first
            ice layer interface.

    Returns:
        dE/dt (J kg^-1 s^-1), zero at the base and surface nodes (set by the
        vertical boundary conditions) and in ice-free cells. With
        `return_base_flux`, also -G at the first half level (J kg^-1 m s^-1;
        times density: W m^-2), which the first inner node gains and the base
        node, held by the BC, does not lose: heat from the bed.
    """
    mx, my = _ice_faces(ice, E.dtype)
    icef = tf.cast(ice, E.dtype)
    H = tf.maximum(thk, thr_ice_thk)

    # Diffusivity on nodes, harmonic mean on faces
    K = tf.where(E >= E_pmp, kappa * K_ratio, kappa)
    Kx = 2.0 * K[:, :, 1:] * K[:, :, :-1] / (K[:, :, 1:] + K[:, :, :-1])
    Ky = 2.0 * K[:, 1:, :] * K[:, :-1, :] / (K[:, 1:, :] + K[:, :-1, :])
    Hx = 0.5 * (H[:, 1:] + H[:, :-1])
    Hy = 0.5 * (H[1:, :] + H[:-1, :])

    # Gradients along layers on faces
    dEdx_f = (E[:, :, 1:] - E[:, :, :-1]) / dx * mx
    dEdy_f = (E[:, 1:, :] - E[:, :-1, :]) / dx * my

    if slope_correction:
        # dE/dz on nodes (centred inside, one-sided at base/surface)
        dz_c = tf.maximum(z[2:] - z[:-2], 1e-3)
        Ez = tf.concat(
            [
                (E[1:2] - E[0:1]) / tf.maximum(z[1:2] - z[0:1], 1e-3),
                (E[2:] - E[:-2]) / dz_c,
                (E[-1:] - E[-2:-1]) / tf.maximum(z[-1:] - z[-2:-1], 1e-3),
            ],
            axis=0,
        )

        # Taper the explicit slope terms where they would be unstable,
        # i.e. where 4 K dt |S| / (dx dz) > 1/2 (thin ice, steep layers).
        dz_loc = tf.maximum(tf.concat([dz_c[:1], dz_c, dz_c[-1:]], axis=0) / 2.0, 1e-3)
        S_abs = tf.sqrt(Sx * Sx + Sy * Sy)
        r_c = 4.0 * K * taper_dt * S_abs / (dx * dz_loc)
        taper = tf.minimum(1.0, 0.5 / tf.maximum(r_c, 1e-12))
        Sx_t = Sx * taper
        Sy_t = Sy * taper
        tx = tf.minimum(taper[:, :, 1:], taper[:, :, :-1])
        ty = tf.minimum(taper[:, 1:, :], taper[:, :-1, :])

        Ezx = 0.5 * (Ez[:, :, 1:] + Ez[:, :, :-1])
        Ezy = 0.5 * (Ez[:, 1:, :] + Ez[:, :-1, :])
        Fx = mx * Hx * Kx * (dEdx_f - tx * Sx_f * Ezx)
        Fy = my * Hy * Ky * (dEdy_f - ty * Sy_f * Ezy)
    else:
        Fx = mx * Hx * Kx * dEdx_f
        Fy = my * Hy * Ky * dEdy_f

    # (A) (1/H) div(H K (grad E - S dE/dz))
    tend = (_div_x(Fx, dx) + _div_y(Fy, dx)) / H[None, ...]

    F_base = tf.zeros_like(thk)
    if slope_correction:
        # (B) -d/dz(K S . grad E): G on nodes, averaged to half levels
        dEdx = _face_to_node_x(dEdx_f, mx)
        dEdy = _face_to_node_y(dEdy_f, my)
        G = -K * (Sx_t * dEdx + Sy_t * dEdy)
        G_half = 0.5 * (G[1:] + G[:-1])
        dz_c = tf.maximum(0.5 * (z[2:] - z[:-2]), 1e-3)
        dGdz = (G_half[1:] - G_half[:-1]) / dz_c
        tend = tend + tf.concat(
            [tf.zeros_like(E[:1]), dGdz, tf.zeros_like(E[:1])], axis=0
        )
        F_base = -G_half[0] * icef

    # Base and surface nodes are set by the vertical solver's BCs
    inner = tf.concat(
        [tf.zeros_like(E[:1]), tf.ones_like(E[1:-1]), tf.zeros_like(E[:1])], axis=0
    )
    tend = tend * inner * icef[None, ...]
    if return_base_flux:
        return tend, F_base
    return tend


def stable_substeps(
    E: tf.Tensor,
    E_pmp: tf.Tensor,
    ice: tf.Tensor,
    dx: float,
    dt_s: float,
    kappa: float,
    K_ratio: float,
) -> Tuple[int, float]:
    """
    Number of explicit sub-steps for term (A): 4 K dt / dx^2 <= 0.9.

    Returns the number of sub-steps and the diffusion number of the full step.
    """
    K = tf.where(E >= E_pmp, kappa * K_ratio, kappa)
    K_max = tf.reduce_max(tf.where(ice[None, ...], K, 0.0))
    r = float(4.0 * K_max * dt_s / (dx * dx))
    return max(1, int(tf.math.ceil(r / 0.9))), r
