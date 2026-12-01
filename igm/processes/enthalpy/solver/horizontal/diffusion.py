#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Horizontal enthalpy diffusion in terrain-following coordinates.

Aschwanden et al. (2012) neglect horizontal diffusion. Here the full 3D
diffusion operator div(K grad E), written in Cartesian (x, y, z), is
transformed to the terrain-following coordinate zeta = (z - b) / H.
With S = grad_zeta(z_k) the slope of the coordinate surface z_k = b + zeta_k H
and grad = grad at constant zeta, the conservative form reads

    div(K grad E) = (1/H) div(H K (grad E - S dE/dz))       (A) horizontal
                  - d/dz(K S . grad E)                      (B) mixed vertical
                  + d/dz(K (1 + |S|^2) dE/dz)               (C) vertical

Terms (A) and (B) are integrated explicitly here (sub-cycled if needed);
term (C) is the existing implicit vertical diffusion with the diffusivity
scaled by (1 + |S|^2) (see `compute_vertical_diffusivity_factor`).

Fluxes through faces shared with ice-free cells are zero, so the scheme
conserves the column-integrated enthalpy sum_ij H_ij E_kij of the ice on
every layer for term (A).
"""

from typing import Tuple

import tensorflow as tf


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
) -> tf.Tensor:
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

    Returns:
        dE/dt (J kg^-1 s^-1), zero at the base and surface nodes (set by the
        vertical boundary conditions) and in ice-free cells.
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

    # Base and surface nodes are set by the vertical solver's BCs
    inner = tf.concat(
        [tf.zeros_like(E[:1]), tf.ones_like(E[1:-1]), tf.zeros_like(E[:1])], axis=0
    )
    return tend * inner * icef[None, ...]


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
