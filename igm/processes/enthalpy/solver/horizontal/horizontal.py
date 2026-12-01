#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import warnings
from typing import Optional

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State
from .utils import compute_advection_upwind
from .diffusion import (
    compute_layer_geometry,
    compute_horizontal_diffusion,
    compute_vertical_diffusivity_factor,
    stable_substeps,
)


def update_horizontal(cfg: DictConfig, state: State) -> None:
    """
    Update enthalpy field for horizontal advection over a time step.

    Applies an upwind advection scheme to transport enthalpy horizontally
    with the ice velocity field.

    Updates state.E (J kg^-1).
    """
    V_U_to_E = state.iceflow.discr_v.enthalpy.V_U_to_E
    state.E -= state.dt * compute_advection_upwind(
        state.U, state.V, V_U_to_E, state.E, state.dx
    )


def update_horizontal_diffusion(
    cfg: DictConfig, state: State, E_pmp: tf.Tensor
) -> Optional[tf.Tensor]:
    """
    Update enthalpy field for horizontal diffusion over a time step.

    Integrates the horizontal and mixed slope terms of the diffusion operator
    explicitly, with as many sub-steps as needed for stability
    (see `diffusion.py`). Does nothing unless
    `solver.horizontal_diffusion.enabled` is set.

    Updates state.E (J kg^-1).

    Returns:
        Factor (1 + |S|^2) for the implicit vertical diffusivity on layer
        interfaces (nz-1, ny, nx), or None if no slope correction applies.
    """
    cfg_hd = cfg.processes.enthalpy.solver.get("horizontal_diffusion", None)
    if cfg_hd is None or not cfg_hd.enabled:
        return None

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

    spy = 31556926.0
    dt_s = float(state.dt) * spy
    n_sub, r = stable_substeps(
        state.E, E_pmp, ice, float(dx), dt_s, kappa, K_ratio
    )
    if n_sub > cfg_hd.max_substeps:
        warnings.warn(
            f"Horizontal enthalpy diffusion: diffusion number {r:.2f} would need "
            f"{n_sub} sub-steps; capped at {cfg_hd.max_substeps}, which may be "
            "unstable. Reduce the time step or increase max_substeps."
        )
        n_sub = int(cfg_hd.max_substeps)

    dt_sub = tf.constant(dt_s / n_sub, dtype=state.E.dtype)
    for _ in range(n_sub):
        state.E = state.E + dt_sub * compute_horizontal_diffusion(
            state.E,
            E_pmp,
            z,
            state.thk,
            Sx_f,
            Sy_f,
            Sx,
            Sy,
            ice,
            dx,
            kappa,
            K_ratio,
            thr,
            slope_correction,
            dt_sub,
        )

    if not slope_correction:
        return None
    ice_f = tf.cast(ice, Sx.dtype)[None, ...]
    return compute_vertical_diffusivity_factor(Sx * ice_f, Sy * ice_f)
