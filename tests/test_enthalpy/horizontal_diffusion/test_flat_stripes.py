#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Flat slab with temperature bands along x (`experiment/flat_stripes.yaml`):
constant air temperature, zero geothermal heat flux, no flow.

Without horizontal diffusion the bands stay as they are below the surface
layer (which relaxes to the air temperature); with it they smooth out as the
cosine series of the bands, each mode decaying as exp(-kappa k^2 t) between
the zero-flux domain edges. Both temperature fields and their difference
(on - off) are written to `output/test_flat_stripes.nc`.
"""

import importlib.util

import numpy as np
import pytest

from .runner import HERE, run_igm, write_on_off

pytestmark = pytest.mark.slow

SPY = 31556926.0

_spec = importlib.util.spec_from_file_location(
    "flat_stripes", HERE / "user" / "code" / "inputs" / "flat_stripes.py"
)
flat_stripes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flat_stripes)


def _analytic(T0: np.ndarray, dx: float, kappa: float, t: float) -> np.ndarray:
    """Diffused T0 (cell-centred, zero-flux edges) after t seconds."""
    nx = T0.size
    L = nx * dx
    xc = (np.arange(nx) + 0.5) * dx
    T = np.full(nx, T0.mean())
    for m in range(1, nx):
        phi = np.cos(m * np.pi * xc / L)
        T += 2.0 * (T0 * phi).mean() * phi * np.exp(-kappa * (m * np.pi / L) ** 2 * t)
    return T


def test_flat_stripes_on_off(tmp_path) -> None:
    # Enough iceflow iterations that the slab is at rest (< 2 cm/yr): with
    # the default 50, the spurious flow shifts the fronts by about one cell
    on = run_igm(tmp_path / "on", "flat_stripes", enabled=True, nbit_init=500)
    off = run_igm(tmp_path / "off", "flat_stripes", enabled=False, nbit_init=500)
    write_on_off(HERE / "output" / "test_flat_stripes.nc", on, off)

    cfg = on["cfg"]
    cfg_in = cfg.inputs.flat_stripes
    th = cfg.processes.enthalpy.thermal
    kappa = th.k_ice / (cfg.processes.iceflow.physics.ice_density * th.c_ice)
    T0 = flat_stripes.stripes(on["x"], cfg_in.band_width, cfg_in.T_cold, cfg_in.T_warm)

    # Away from the surface, which is held at the air temperature
    T_on = on["T"][:, :-2] - th.T_pmp_ref  # (time, z, y, x), °C
    T_off = off["T"][:, :-2] - th.T_pmp_ref
    assert np.isfinite(T_on).all() and np.isfinite(T_off).all()

    # No horizontal diffusion: the bands stay. The tolerance covers the
    # residual flow (~1 cm/yr) of the iceflow solve on the flat slab,
    # which smears the 20 K fronts by ~0.2 K.
    drift = np.abs(T_off - T0)
    assert drift.max() < 1.0 and drift.mean() < 0.1

    # Horizontal diffusion: the bands smooth out, monotonically, and the
    # mean of each layer is conserved (zero flux through the domain edges)
    amp = T_on.std(axis=-1).mean(axis=(1, 2))
    assert (np.diff(amp) < 0).all()
    assert amp[-1] < 0.5 * T0.std()
    np.testing.assert_allclose(T_on.mean(axis=-1), T0.mean(), atol=0.05)

    # ... as the analytic solution, at every record (t=0 is the initial state,
    # since `time` runs before `enthalpy` in the process list)
    for i, t in enumerate(on["time"]):
        expected = _analytic(T0, float(cfg_in.dx), kappa, t * SPY)
        np.testing.assert_allclose(T_on[i], np.broadcast_to(expected, T_on[i].shape), atol=0.1)
