#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

import tensorflow as tf
from omegaconf import DictConfig

from igm.common import State

from .horizontal import update_horizontal, update_horizontal_diffusion
from .vertical import update_vertical
from .drainage import update_drainage


def update_enthalpy(
    cfg: DictConfig,
    state: State,
    strain_heat: tf.Tensor,
    friction_heat: tf.Tensor,
    E_pmp: tf.Tensor,
    E_s: tf.Tensor,
    ocean: tf.Tensor,
    E_shelf: tf.Tensor,
) -> None:
    """
    Update the enthalpy field over a time step.

    Performs the complete enthalpy evolution including horizontal advection
    (explicit), optional horizontal diffusion (explicit, sub-cycled),
    vertical advection-diffusion (implicit), and water drainage.

    Args:
        strain_heat: Volumetric strain heating rate (W m^-3).
        friction_heat: Areal frictional heating rate at the bed (W m^-2).
        E_pmp: Pressure melting point enthalpy (J kg^-1).
        E_s: Surface enthalpy boundary condition (J kg^-1).
        ocean: Columns in contact with the ocean (floating ice, ice-free ocean).
        E_shelf: Basal enthalpy of these columns (J kg^-1).

    Updates state.E (J kg^-1) and state.basal_melt_rate (m ice yr^-1), which
    is 0 in contact with the ocean (the water drained there is discarded).
    """
    # Horizontal advection (explicit)
    update_horizontal(cfg, state)

    # Horizontal diffusion (explicit, optional); returns the (1 + |S|^2)
    # factor on the vertical diffusivity from the layer-slope correction
    K_scale = update_horizontal_diffusion(cfg, state, E_pmp)

    # Vertical advection-diffusion (implicit)
    update_vertical(
        cfg, state, strain_heat, friction_heat, E_pmp, E_s, ocean, E_shelf, K_scale
    )

    # Drainage
    update_drainage(cfg, state, E_pmp)

    # Prevent refreezing if needed
    allow_basal_refreezing = cfg.processes.enthalpy.solver.allow_basal_refreezing
    if not allow_basal_refreezing:
        state.basal_melt_rate = tf.maximum(state.basal_melt_rate, 0.0)

    # The ocean-induced melt of floating ice is that of the bmb process.
    state.basal_melt_rate = tf.where(ocean, 0.0, state.basal_melt_rate)
