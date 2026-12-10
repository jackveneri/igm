#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Synthetic nunatak: a Gaussian peak at the centre of a flat bed, poking out of
an ice sheet. Its surface is flat at `ice_surface` by default, so the ice is at
rest (no driving stress); `surface_dome` > 0 raises it near the peak, so that
it slopes away from it.
Air temperature follows a lapse rate, so the exposed summit is the coldest.
The ice starts from a conductive profile (surface to the geothermal
gradient, capped at the melting point) instead of the default all-temperate
state.
"""

import numpy as np
import tensorflow as tf

from igm.processes.iceflow.vertical.utils import compute_zeta


def run(cfg, state):
    c = cfg.inputs.nunatak
    n, L = int(c.n), float(c.L)

    x = np.linspace(0.0, L, n)
    X, Y = np.meshgrid(x, x)
    dx = x[1] - x[0]
    r2 = (X - L / 2) ** 2 + (Y - L / 2) ** 2

    topg = c.bed_base + c.peak_height * np.exp(-r2 / (2 * c.peak_width**2))
    surf = c.ice_surface + c.surface_dome * np.exp(-r2 / (2 * c.dome_width**2))
    thk = np.maximum(surf - topg, 0.0)
    usurf = topg + thk

    # Mean annual air temperature (degC) with a lapse rate on the top surface
    T_air = c.T_sea_level - c.lapse_rate * usurf

    # Initial enthalpy: conductive profile in the ice, capped at 0 degC
    th = cfg.processes.enthalpy.thermal
    Nz = int(cfg.processes.enthalpy.numerics.Nz)
    zeta = compute_zeta(Nz, 1.0 / cfg.processes.enthalpy.numerics.vert_spacing).numpy()
    depth = (1.0 - zeta)[:, None, None] * thk[None]
    T = np.minimum(T_air[None] + th.basal_heat_flux_ref / th.k_ice * depth, 0.0)
    E = th.c_ice * (T + th.T_pmp_ref - th.T_ref)

    f32 = lambda a: tf.Variable(np.asarray(a, np.float32), trainable=False)
    state.x = tf.constant(x, dtype=tf.float32)
    state.y = tf.constant(x, dtype=tf.float32)
    state.dx = f32(dx)
    state.dX = f32(dx * np.ones_like(X))
    state.topg = f32(topg)
    state.thk = f32(thk)
    state.usurf = f32(usurf)
    state.smb = f32(np.zeros_like(X))
    state.air_temp = f32(T_air[None])
    state.E = tf.constant(E, dtype=tf.float32)
