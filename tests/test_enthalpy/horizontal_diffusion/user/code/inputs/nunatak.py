#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Synthetic nunatak: a peak (Gaussian by default, see `peak_exponent`) on a flat bed, poking out of
an ice sheet. The domain is L wide in x and `Ly` long in y (default L,
square); the peak sits in the middle in x and at `peak_y` in y (default the
middle). Its surface is flat at `ice_surface` by default, so the ice is at
rest (no driving stress); `surface_dome` > 0 raises it near the peak, so that
it slopes away from it.
`bed_slope_y` tilts the bed uniformly in y (rising towards +y, level with
`bed_base` at the peak), for an alpine-like setting; 0 keeps it flat. With `slope_break_y`
set, the slope changes to `bed_slope_y_upper` above that y (a steeper upper
valley, as a high accumulation basin), smoothed over `slope_break_width`
(see `upper_valley`). `wall_height` and
`wall_width` add side walls along the x edges (see `valley_walls`), so the
sloping bed becomes a valley. `bare_peak_above` keeps the upper peak free
of ice (an icemask for the SMB process), as a nunatak. With `ice_surface`
below the bed the run starts ice-free, for experiments where a climate and
SMB process grow the glacier.
Air temperature follows a lapse rate, so the exposed summit is the coldest.
The ice starts from a conductive profile (surface to the geothermal
gradient, capped at the melting point) instead of the default all-temperate
state.
"""

import numpy as np
import tensorflow as tf

from igm.processes.iceflow.vertical.utils import compute_zeta


def valley_walls(X, L, height, width):
    """
    Side walls along the x edges: a raised-cosine rise of `height` m over
    the `width` m next to each edge, flat at the edge (where a symmetric
    boundary mirrors it into a ridge) and at its foot; steepest slope
    pi height / (2 width), half way up. height 0: none.
    """
    d = np.minimum(X, L - X)  # distance to the nearer x edge
    ramp = 0.5 * (1.0 + np.cos(np.pi * np.minimum(d / width, 1.0)))
    return height * ramp


def upper_valley(Y, break_y, extra_slope, width):
    """Extra bed height above y = break_y: a slope change of extra_slope,
    smoothed over width (softplus), so the bed has no kink.

    Far above the break it adds extra_slope (Y - break_y), far below it zero.
    """
    if break_y is None or extra_slope == 0.0:
        return np.zeros_like(Y)
    u = (Y - float(break_y)) / width
    return extra_slope * width * np.logaddexp(0.0, u)


def run(cfg, state):
    c = cfg.inputs.nunatak
    n, L = int(c.n), float(c.L)

    x = np.linspace(0.0, L, n)
    dx = x[1] - x[0]
    # Domain length in y (default L: square); same spacing as in x
    Ly = c.get("Ly", None)
    Ly = L if Ly is None else float(Ly)
    ny = int(round(Ly / dx)) + 1
    y = dx * np.arange(ny)
    X, Y = np.meshgrid(x, y)
    # Peak centred in x, at peak_y in y (default: the middle)
    py = c.get("peak_y", None)
    py = 0.5 * y[-1] if py is None else float(py)
    r2 = (X - L / 2) ** 2 + (Y - py) ** 2

    # Optional uniform slope in y (rising towards +y), level at the peak:
    # bed_base is the valley floor at the nunatak
    slope_y = float(c.get("bed_slope_y", 0.0))
    # exp(-(r / width)^p / 2): p = 2 is a Gaussian (flat, rounded summit),
    # p = 1 a pointed one, steepest at the apex (height / (2 width))
    p = float(c.get("peak_exponent", 2.0))
    peak = c.peak_height * np.exp(-0.5 * (np.sqrt(r2) / c.peak_width) ** p)
    topg = (
        c.bed_base
        + slope_y * (Y - py)
        + upper_valley(
            Y,
            c.get("slope_break_y", None),
            float(c.get("bed_slope_y_upper", slope_y)) - slope_y,
            float(c.get("slope_break_width", 2000.0)),
        )
        + peak
        + valley_walls(X, L, float(c.get("wall_height", 0.0)), float(c.get("wall_width", 1.0)))
    )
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
    state.y = tf.constant(y, dtype=tf.float32)
    state.dx = f32(dx)
    state.dX = f32(dx * np.ones_like(X))
    state.topg = f32(topg)
    state.thk = f32(thk)
    state.usurf = f32(usurf)
    state.smb = f32(np.zeros_like(X))
    state.air_temp = f32(T_air[None])

    # Bare nunatak: where the peak rises more than `bare_peak_above` m over
    # the valley floor, icemask = 0, so the SMB process removes any
    # accumulation there (smb.smb_outside_icemask): wind and avalanches
    # keep the summit free of ice. null: no mask.
    bare = c.get("bare_peak_above", None)
    if bare is not None:
        state.icemask = f32(np.where(peak > float(bare), 0.0, 1.0))
    state.E = tf.constant(E, dtype=tf.float32)
