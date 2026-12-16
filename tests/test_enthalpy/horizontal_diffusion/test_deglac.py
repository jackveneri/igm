#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Pieces of the deglaciation experiments: bed slope, restart, forcing."""

import importlib.util
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from omegaconf import OmegaConf

from .runner import HERE


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / "user" / "code" / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nunatak = _load("nunatak_input", "inputs/nunatak.py")
restart_fields = _load("restart_fields", "inputs/restart_fields.py")
bt = _load("bedrock_thermal_deglac", "processes/bedrock_thermal/bedrock_thermal.py")
forcing = _load("make_forcing", "forcing/make_forcing.py")


def _nunatak_cfg(**over):
    c = OmegaConf.load(HERE / "user" / "conf" / "inputs" / "nunatak.yaml")
    c.nunatak.update(over)
    thermal = {"basal_heat_flux_ref": 0.065, "k_ice": 2.1, "c_ice": 2009.0,
               "T_pmp_ref": 273.15, "T_ref": 223.15}
    return OmegaConf.create({"inputs": c, "processes": {"enthalpy": {
        "thermal": thermal, "numerics": {"Nz": 5, "vert_spacing": 1.0}}}})


def test_bed_slope_is_uniform_in_y() -> None:
    cfg = _nunatak_cfg(n=41, L=40000.0, bed_slope_y=0.01, peak_height=0.0, ice_surface=0.0)
    st = SimpleNamespace()
    nunatak.run(cfg, st)
    topg = st.topg.numpy()
    y = st.y.numpy()
    np.testing.assert_allclose(topg[:, 0], 1000.0 + 0.01 * (y - 20000.0), atol=1e-3)
    np.testing.assert_allclose(topg, topg[:, :1] * np.ones((1, 41)), atol=1e-3)  # none in x
    assert float(st.thk.numpy().max()) == 0.0  # ice-free start


def test_upper_valley_slope_break() -> None:
    """Steeper upper valley: slope 5 % far below the break, 12 % far above."""
    cfg = _nunatak_cfg(n=161, L=40000.0, bed_slope_y=0.05, slope_break_y=25000.0,
                       bed_slope_y_upper=0.12, slope_break_width=1000.0,
                       peak_height=0.0, ice_surface=0.0)
    st = SimpleNamespace()
    nunatak.run(cfg, st)
    topg, y = st.topg.numpy()[:, 0], st.y.numpy()
    slope = np.diff(topg) / np.diff(y)
    ym = 0.5 * (y[1:] + y[:-1])
    np.testing.assert_allclose(slope[ym < 18000.0], 0.05, atol=1e-3)
    np.testing.assert_allclose(slope[ym > 32000.0], 0.12, atol=1e-3)
    assert np.all(np.diff(slope) > -1e-4)  # smooth, monotonic (to float32 rounding)
    np.testing.assert_allclose(topg[y < 18000.0], 1000.0 + 0.05 * (y[y < 18000.0] - 20000.0), atol=0.1)


def test_long_domain_and_peak_position() -> None:
    """Ly makes the domain rectangular (same spacing); the peak sits at peak_y,
    where the sloping floor equals bed_base."""
    cfg = _nunatak_cfg(n=81, L=40000.0, Ly=80000.0, peak_y=55000.0,
                       bed_slope_y=0.01, peak_height=1000.0, peak_width=1000.0)
    st = SimpleNamespace()
    nunatak.run(cfg, st)
    x, y, topg = st.x.numpy(), st.y.numpy(), st.topg.numpy()
    assert topg.shape == (161, 81)
    np.testing.assert_allclose(y[-1], 80000.0)
    np.testing.assert_allclose(np.diff(y), x[1] - x[0], rtol=1e-6)
    i, j = np.unravel_index(np.argmax(topg), topg.shape)
    assert (y[i], x[j]) == (55000.0, 20000.0)
    np.testing.assert_allclose(topg[i, j], 2000.0, atol=1e-2)
    np.testing.assert_allclose(topg[y < 40000.0, j], 1000.0 + 0.01 * (y[y < 40000.0] - 55000.0), atol=0.1)


def test_valley_walls() -> None:
    """Raised-cosine walls: full height and flat at the x edges, none inside."""
    cfg = _nunatak_cfg(n=81, L=40000.0, peak_height=0.0, wall_height=1000.0, wall_width=3000.0)
    st = SimpleNamespace()
    nunatak.run(cfg, st)
    topg, x = st.topg.numpy(), st.x.numpy()
    np.testing.assert_allclose(topg[:, 0], 2000.0, atol=1e-3)
    np.testing.assert_allclose(topg[:, -1], 2000.0, atol=1e-3)
    np.testing.assert_allclose(topg[:, (x > 3000.0) & (x < 37000.0)], 1000.0, atol=1e-3)
    d = np.minimum(x, 40000.0 - x)
    expected = 1000.0 + 500.0 * (1.0 + np.cos(np.pi * np.minimum(d / 3000.0, 1.0)))
    np.testing.assert_allclose(topg[0], expected, atol=1e-2)
    slope = np.abs(np.diff(topg[0])) / (x[1] - x[0])
    assert np.isclose(slope.max(), np.pi * 1000.0 / 6000.0, rtol=0.05)


def test_bare_peak_mask() -> None:
    """icemask 0 where the peak rises more than bare_peak_above over the floor."""
    cfg = _nunatak_cfg(n=81, L=40000.0, bed_slope_y=0.03, bare_peak_above=600.0)
    st = SimpleNamespace()
    nunatak.run(cfg, st)
    X, Y = np.meshgrid(st.x.numpy(), st.y.numpy())
    r = np.hypot(X - 20000.0, Y - 20000.0)
    r_bare = 1500.0 * np.sqrt(2.0 * np.log(1700.0 / 600.0))  # ~2.16 km
    mask = st.icemask.numpy()
    assert (mask[r < r_bare - 300.0] == 0.0).all() and (mask[r > r_bare + 300.0] == 1.0).all()

    st = SimpleNamespace()
    nunatak.run(_nunatak_cfg(n=21), st)
    assert not hasattr(st, "icemask")  # default: no mask


def test_flat_bed_unchanged_by_default() -> None:
    st = SimpleNamespace()
    nunatak.run(_nunatak_cfg(n=21, peak_height=0.0), st)
    np.testing.assert_allclose(st.topg.numpy(), 1000.0)


def test_restart_fields_makes_3d_fields_tensors() -> None:
    st = SimpleNamespace(E=tf.Variable(tf.ones((3, 4, 4))), thk=tf.Variable(tf.ones((4, 4))))
    restart_fields.run(None, st)
    assert not isinstance(st.E, tf.Variable) and isinstance(st.thk, tf.Variable)
    st.E -= 1.0  # what the enthalpy solver does


def test_rock_restart_keeps_loaded_temperature(monkeypatch) -> None:
    cfg = OmegaConf.create({"processes": {
        **OmegaConf.load(HERE / "user" / "conf" / "processes" / "bedrock_thermal.yaml"),
        "enthalpy": {"thermal": {"T_ref": 223.15}}}})
    cfg.processes.bedrock_thermal.spinup = False
    n = 5
    monkeypatch.setattr(bt, "top_temperature", lambda cfg, state: tf.fill((n, n), 263.15))
    topg = tf.constant(np.full((n, n), 1500.0), tf.float32)

    fresh = SimpleNamespace(topg=topg, E=0.0, dx=tf.constant(100.0))
    bt.initialize(cfg, fresh)
    loaded = fresh.T_rock + 5.0  # e.g. from load_ncdf
    q_loaded = fresh.q_rock + 0.01

    st = SimpleNamespace(topg=topg, E=0.0, dx=tf.constant(100.0),
                         T_rock=tf.Variable(loaded), q_rock=tf.Variable(q_loaded))
    bt.initialize(cfg, st)
    np.testing.assert_allclose(st.T_rock.numpy(), loaded.numpy(), atol=1e-4)
    np.testing.assert_allclose(st.basal_heat_flux.numpy(), q_loaded.numpy(), atol=1e-7)

    # A T_rock on another grid is not a restart: rebuilt
    st = SimpleNamespace(topg=topg, E=0.0, dx=tf.constant(100.0), T_rock=tf.zeros((3, n, n)))
    bt.initialize(cfg, st)
    np.testing.assert_allclose(st.T_rock.numpy(), fresh.T_rock.numpy())


def test_forcing_table(tmp_path) -> None:
    rec = tmp_path / "rec.csv"
    age = np.arange(50.0, 30001.0)
    np.savetxt(rec, np.column_stack([age, -age / 2000.0]), delimiter=",")
    a, d = forcing.load_record(rec)
    assert a[0] == 0.0 and d[0] == 0.0 and np.all(np.diff(a) == 1)
    rows = np.array(forcing.forcing_table(a, d, amplitude=0.5, gamma=0.07, t_start=-20000.0))
    assert rows[0, 0] == -20000.0 and rows[-1, 0] == 0.0 and len(rows) == 201
    np.testing.assert_allclose(rows[0, 1], 0.5 * -10.0, atol=1e-3)  # bin mean of a linear record
    np.testing.assert_allclose(rows[:, 2], 100.0 * np.exp(0.07 * rows[:, 1]))

    forcing.main([str(rec), "--amplitude", "0.5", "--out", str(tmp_path / "f")])
    const = OmegaConf.load(tmp_path / "f_constant.yaml")
    arr = np.array(const.climate_change_array[1:], float)
    np.testing.assert_allclose(arr[:, 1], rows[0, 1])
