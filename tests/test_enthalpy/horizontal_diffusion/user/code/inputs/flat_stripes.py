#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Flat slab with a striped initial temperature, to isolate horizontal diffusion.

Flat bed and surface (no driving stress, hence no flow and no dissipation),
uniform thickness, constant air temperature and zero geothermal heat flux.
The initial temperature alternates between `T_cold` and `T_warm` in bands
of width `band_width` along x; it is uniform in y and with depth.
"""

import numpy as np
import tensorflow as tf


def stripes(x: np.ndarray, band_width: float, T_cold: float, T_warm: float) -> np.ndarray:
    """Initial temperature (°C) at x: cold and warm bands, starting cold."""
    band = np.floor((x - x[0]) / band_width).astype(int)
    return np.where(band % 2 == 0, T_cold, T_warm)


def run(cfg, state):
    cfg_init = cfg.inputs.flat_stripes
    cfg_thermal = cfg.processes.enthalpy.thermal
    nx, ny = int(cfg_init.nx), int(cfg_init.ny)
    dx = float(cfg_init.dx)
    Nz = int(cfg.processes.enthalpy.numerics.Nz)

    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    X, _ = np.meshgrid(x, y)
    ones = np.ones_like(X)

    def var(a):
        return tf.Variable(a, dtype=tf.float32, trainable=False)

    state.x = tf.constant(x, dtype=tf.float32)
    state.y = tf.constant(y, dtype=tf.float32)
    state.dx = var(dx)
    state.dX = var(dx * ones)
    state.topg = var(0.0 * ones)
    state.thk = var(float(cfg_init.H) * ones)
    state.usurf = var(float(cfg_init.H) * ones)
    state.smb = var(0.0 * ones)
    state.air_temp = var(float(cfg_init.T_air) * ones[None, ...])
    state.basal_heat_flux = var(0.0 * ones)

    # Cold ice everywhere: E = c_ice (T - T_ref), T in K. Kept by the
    # enthalpy module, which only sets E when the state has none.
    T = stripes(x, float(cfg_init.band_width), float(cfg_init.T_cold), float(cfg_init.T_warm))
    T_K = cfg_thermal.T_pmp_ref + np.broadcast_to(T, (Nz, ny, nx))
    state.E = tf.constant(cfg_thermal.c_ice * (T_K - cfg_thermal.T_ref), dtype=tf.float32)
