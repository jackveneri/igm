#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Restart helper, listed after `load_ncdf`: `load_ncdf` loads every field as a
tf.Variable, but the enthalpy solver updates `E` in place as a tensor
(`state.E -= ...`), which a tf.Variable refuses. This turns the loaded 3D
fields (E, T, T_rock, z_rock, ...) into tensors; 2D fields stay variables.
"""

import tensorflow as tf


def run(cfg, state):
    for name, value in list(vars(state).items()):
        if isinstance(value, tf.Variable) and len(value.shape) == 3:
            setattr(state, name, tf.convert_to_tensor(value))
