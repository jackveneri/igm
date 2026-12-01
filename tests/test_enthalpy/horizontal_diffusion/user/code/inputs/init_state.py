#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Synthetic valley-glacier geometry for the horizontal-diffusion run."""

import numpy as np
import tensorflow as tf


def run(cfg, state):
    cfg_init = cfg.inputs.init_state
    n = int(cfg_init.n)
    L = float(cfg_init.L)

    x = np.linspace(0.0, L, n)
    y = np.linspace(0.0, L, n)
    X, Y = np.meshgrid(x, y)
    dx = x[1] - x[0]

    # Tilted bed and a parabolic ice cap: sloping, thinning layers
    topg = 2000.0 - float(cfg_init.bed_slope) * X
    r2 = ((X - L / 2) / (0.45 * L)) ** 2 + ((Y - L / 2) / (0.45 * L)) ** 2
    thk = np.maximum(float(cfg_init.H_max) * (1.0 - r2), 0.0)

    state.x = tf.constant(x, dtype=tf.float32)
    state.y = tf.constant(y, dtype=tf.float32)
    state.dx = tf.Variable(dx, dtype=tf.float32, trainable=False)
    state.dX = tf.Variable(dx * np.ones_like(X), dtype=tf.float32, trainable=False)
    state.topg = tf.Variable(topg, dtype=tf.float32, trainable=False)
    state.thk = tf.Variable(thk, dtype=tf.float32, trainable=False)
    state.usurf = tf.Variable(topg + thk, dtype=tf.float32, trainable=False)
    state.smb = tf.Variable(np.zeros_like(X), dtype=tf.float32, trainable=False)
    # Cold surface with a warm spot, so horizontal gradients exist
    T_air = -20.0 + 15.0 * np.exp(-((X - 0.3 * L) ** 2 + (Y - L / 2) ** 2) / (0.1 * L) ** 2)
    state.air_temp = tf.Variable(T_air[None, ...], dtype=tf.float32, trainable=False)
