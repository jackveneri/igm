#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Tests for the `bedrock_thermal` user module (3D conduction in the bed)."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from netCDF4 import Dataset
from omegaconf import OmegaConf

from .runner import CPU_ONLY, HERE

_PATH = HERE / "user" / "code" / "processes" / "bedrock_thermal" / "bedrock_thermal.py"
_spec = importlib.util.spec_from_file_location("bedrock_thermal", _PATH)
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)

SPY = bt.SPY
K, G = 2.5, 0.065


def _cfg(horizontal=True):
    cfg = OmegaConf.load(HERE / "user" / "conf" / "processes" / "bedrock_thermal.yaml")
    cfg.bedrock_thermal.horizontal = horizontal
    return OmegaConf.create({"processes": cfg})


def _state(topg, dx, Nz=21, depth=2000.0, T_rock=None):
    topg = tf.constant(topg, tf.float32)
    zeta = bt.rock_levels(Nz, 4.0)
    z = bt.rock_elevation(zeta, topg, float(tf.reduce_min(topg)) - depth)
    return SimpleNamespace(topg=topg, z_rock=z, dx=tf.constant(dx), T_rock=T_rock)


def test_levels_refined_at_bed() -> None:
    zeta = bt.rock_levels(21, 4.0).numpy()
    assert zeta[0] == 0.0 and np.isclose(zeta[-1], 1.0)
    dz = np.diff(zeta)
    assert (dz > 0).all() and dz[-1] < dz[0] / 3


@pytest.mark.parametrize("horizontal", [False, True])
def test_flat_bed_converges_to_geothermal_gradient(horizontal) -> None:
    """From a uniform start, a flat slab relaxes to the 1D steady state."""
    n = 6
    st = _state(np.zeros((n, n)), 500.0)
    T_top = tf.fill((n, n), 260.0)
    st.T_rock = tf.fill(st.z_rock.shape, 260.0)
    cfg = _cfg(horizontal)
    for _ in range(400):
        bt.step(cfg, st, T_top, 2000.0 * SPY)
    T_exact = 260.0 + G / K * (0.0 - st.z_rock.numpy())
    np.testing.assert_allclose(st.T_rock.numpy(), T_exact, atol=0.05)
    q = bt.top_heat_flux(st.T_rock, st.z_rock, K).numpy()
    np.testing.assert_allclose(q, G, rtol=0.02)


def test_tilted_bed_keeps_exact_3d_steady_state() -> None:
    """
    T = A - (G/k) z is a steady 3D solution for any bed if T_top matches.
    Along the sloping layers T varies, so this checks the slope terms:
    plain along-layer diffusion would make it drift.
    """
    n, dx, S = 12, 200.0, 0.4
    x = np.arange(n) * dx
    topg = np.tile(3000.0 - S * x, (n, 1))
    st = _state(topg, dx)
    T_exact = 300.0 - G / K * st.z_rock
    st.T_rock = T_exact
    T_top = T_exact[-1]

    for horizontal, tol in [(True, 0.05), (False, 0.05)]:
        st.T_rock = T_exact
        for _ in range(50):
            bt.step(_cfg(horizontal), st, T_top, 100.0 * SPY)
        err = np.abs(st.T_rock.numpy() - T_exact.numpy())[:, :, 1:-1].max()
        assert err < tol, (horizontal, err)
        # Heat through the bed per unit horizontal area: G, as T is uniform
        # at fixed z. The vertical part alone would be (1 + S^2) G; the mixed
        # part (B) through the bed, -S^2 G, must be in q_bed too
        q = st.q_rock.numpy()[:, 1:-1]
        np.testing.assert_allclose(q, G, rtol=0.01, err_msg=str(horizontal))


def test_bed_flux_is_what_the_rock_loses() -> None:
    """
    Energy budget of one step under a steep peak, from a state that is not
    steady in 3D (1D profiles, air temperature with a lapse rate) and a jump
    of the top temperature: what the rock loses, plus G through the bottom,
    is the q_rock it hands to the ice and the air, summed over the domain.
    """
    n, dx = 31, 500.0
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    topg = 1000.0 + 1700.0 * np.exp(-(X**2 + Y**2) / (2 * 1500.0**2))
    st = _state(topg, dx)
    T_air = tf.constant(273.15 - 0.0065 * topg, tf.float32)
    st.T_rock = T_air[None] + G / K * (st.topg[None] - st.z_rock)
    T_top = T_air + 0.5  # the top half-cells store heat too
    cfg = _cfg()

    z = st.z_rock.numpy().astype(np.float64)
    dz = np.diff(z, axis=0)
    V = np.concatenate([0.5 * dz[:1], 0.5 * (dz[1:] + dz[:-1]), 0.5 * dz[-1:]])
    rho_c = 2700.0 * 850.0
    dt = 20.0 * SPY
    T0 = st.T_rock.numpy().astype(np.float64)
    bt.step(cfg, st, T_top, dt)
    T1 = st.T_rock.numpy().astype(np.float64)
    loss = rho_c * (V * (T0 - T1)).sum() / dt + G * n * n
    np.testing.assert_allclose(st.q_rock.numpy().sum(), loss, rtol=1e-3)


def _storage_drift(T_ref, n_steps=500, dt_yr=0.1):
    """Heat (W m^-2) a held exact 1D steady state gains in float32 steps."""
    n = 6
    st = _state(np.zeros((n, n)), 250.0)
    cfg = _cfg(horizontal=False)
    if T_ref is not None:
        cfg.processes.enthalpy = {"thermal": {"T_ref": T_ref}}
    z = st.z_rock.numpy().astype(np.float64)
    T_exact = 263.15 - G / K * z
    st.T_rock = tf.constant(T_exact, tf.float32)
    T_top = tf.constant(T_exact[-1], tf.float32)
    for _ in range(n_steps):
        bt.step(cfg, st, T_top, dt_yr * SPY)
    dz = np.diff(z, axis=0)
    V = np.concatenate([0.5 * dz[:1], 0.5 * (dz[1:] + dz[:-1]), 0.5 * dz[-1:]])
    dT = st.T_rock_rel.numpy().astype(np.float64) - (T_exact - (223.15 if T_ref is None else T_ref))
    return 2700.0 * 850.0 * (V * dT).sum(0).mean() / (n_steps * dt_yr * SPY)


def test_rock_state_relative_to_T_ref_keeps_short_steps_exact() -> None:
    """
    Short float32 steps round the whole field every step: in kelvin (T_ref 0)
    a held steady state loses heat, relative to the enthalpy T_ref it does not.
    """
    drift_ref = _storage_drift(None)  # T_ref = 223.15 K, IGM's default
    drift_kelvin = _storage_drift(0.0)
    assert abs(drift_ref) < 0.002 * G, drift_ref
    assert abs(drift_kelvin) > 5 * abs(drift_ref), (drift_kelvin, drift_ref)


def test_T_rock_set_from_outside_is_picked_up() -> None:
    """Setting T_rock (K) resyncs the relative state the steps work on."""
    st = _state(np.zeros((4, 4)), 100.0)
    st.T_rock = tf.fill(st.z_rock.shape, 250.0)
    bt.step(_cfg(), st, tf.fill((4, 4), 250.0), 1.0 * SPY)
    np.testing.assert_allclose(st.T_rock_rel.numpy() + 223.15, st.T_rock.numpy(), atol=1e-4)
    st.T_rock = tf.fill(st.z_rock.shape, 260.0)
    bt.step(_cfg(), st, tf.fill((4, 4), 260.0), 1.0 * SPY)
    assert np.abs(st.T_rock.numpy()[1:] - 260.0).max() < 0.1


def test_rock_geometry_is_cached_per_grid() -> None:
    """The fixed geometry is reused for the same z_rock, rebuilt for another."""
    st_a = _state(np.tile(500.0 - 0.3 * np.arange(8) * 100.0, (8, 1)), 100.0)
    st_b = _state(np.zeros((8, 8)), 100.0)
    geo_a = bt.rock_geometry(st_a.z_rock, st_a.dx)
    assert geo_a["slope_over_dz"] > 0
    assert bt.rock_geometry(st_a.z_rock, st_a.dx)["Sx"] is geo_a["Sx"]  # reused
    geo_b = bt.rock_geometry(st_b.z_rock, st_b.dx)
    assert geo_b["slope_over_dz"] == 0.0 and geo_a["slope_over_dz"] > 0  # own copy
    assert bt.rock_geometry(st_a.z_rock, st_a.dx)["Sx"] is not geo_a["Sx"]  # rebuilt
    np.testing.assert_allclose(
        bt.rock_geometry(st_a.z_rock, st_a.dx)["Sx"].numpy(),
        bt.layer_slopes(st_a.z_rock, st_a.dx)[2].numpy(),
    )


def _vertical_operator(T, z, K_half):
    """Term (C), d/dz(K_half dT/dz), on interior nodes (numpy)."""
    dz = np.diff(z, axis=0)
    F = K_half * np.diff(T, axis=0) / dz
    return np.diff(F, axis=0) / (0.5 * (dz[1:] + dz[:-1]))


def test_slope_terms_give_cartesian_laplacian() -> None:
    """
    T = a z^2 under a tilted bed: the Cartesian Laplacian is 2a everywhere.
    (A) + (B) + (C) with (1 + |S|^2) must reproduce it; dropping the slope
    terms (diffusion along the sloping layers) must not.
    """
    n, dx, S, a = 16, 100.0, 0.3, 1.0e-3
    kappa = K / (2700.0 * 850.0)
    x = np.arange(n) * dx
    st = _state(np.tile(3000.0 - S * x, (n, 1)), dx, Nz=41, depth=400.0)
    z = st.z_rock
    T = tf.constant(a * (z.numpy() - 1000.0) ** 2, tf.float32)
    H = z[-1] - z[0]
    Sx_f, Sy_f, Sx, Sy = bt.layer_slopes(z, st.dx)

    AB = bt.compute_horizontal_diffusion(
        T, z, H, Sx_f, Sy_f, Sx, Sy, st.dx, kappa, tf.constant(1.0)
    ).numpy()[1:-1]
    C = _vertical_operator(T.numpy(), z.numpy(), kappa * bt.vertical_factor(Sx, Sy).numpy())
    total = (AB + C)[:, 2:-2, 2:-2]
    np.testing.assert_allclose(total, 2 * a * kappa, rtol=0.03)

    zero = [tf.zeros_like(v) for v in (Sx_f, Sy_f, Sx, Sy)]
    AB0 = bt.compute_horizontal_diffusion(
        T, z, H, *zero, st.dx, kappa, tf.constant(1.0)
    ).numpy()[1:-1]
    C0 = _vertical_operator(T.numpy(), z.numpy(), kappa)
    plain = (AB0 + C0)[:, 2:-2, 2:-2]
    assert np.abs(plain / (2 * a * kappa) - 1).max() > 0.05


def test_long_steps_stable_on_steep_peak() -> None:
    """
    Spin-up steps (500 yr) under a steep peak with thin top rock layers
    (slope * dx / dz ~ 4). With the implicit (C) solve once per step instead
    of in every sub-step, this grows by orders of magnitude within 20 steps.
    """
    n, dx = 41, 125.0
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    topg = 1000.0 + 1700.0 * np.exp(-(X**2 + Y**2) / (2 * 1500.0**2))
    st = _state(topg, dx, Nz=41)
    T_top = tf.constant(273.15 - 0.0065 * topg, tf.float32)
    st.T_rock = T_top[None] + G / K * (st.topg[None] - st.z_rock)
    cfg = _cfg()
    cfg.processes.bedrock_thermal.max_substeps = 1000
    T0 = st.T_rock.numpy()
    for _ in range(20):
        bt.step(cfg, st, T_top, 500.0 * SPY)
    change = np.abs(st.T_rock.numpy() - T0).max()
    assert np.isfinite(change) and change < 50.0, change


def test_check_finite_stops_on_nan() -> None:
    st = SimpleNamespace(t=tf.constant(12.0), T_rock=tf.constant([1.0, 2.0]))
    bt.check_finite(st, "T_rock", "here")  # finite: passes
    st.T_rock = tf.constant([1.0, np.nan])
    with pytest.raises(FloatingPointError, match=r"state.T_rock at t = 12.00"):
        bt.check_finite(st, "T_rock", "here")


def test_zero_step_is_a_no_op() -> None:
    st = _state(np.zeros((4, 4)), 100.0)
    st.T_rock = tf.fill(st.z_rock.shape, 250.0)
    bt.step(_cfg(), st, tf.fill((4, 4), 250.0), 0.0)
    assert np.isfinite(st.T_rock.numpy()).all()


def test_relax_top_is_exponential() -> None:
    """The rock top follows its target as 1 - exp(-dt / tau); tau = 0 at once."""
    T_now, T_target = tf.constant([250.0, 270.0]), tf.constant([260.0, 260.0])
    for dt, tau in [(1.0, 10.0), (10.0, 10.0), (0.08, 10.0), (1000.0, 10.0)]:
        theta = 1.0 - np.exp(-dt / tau)
        expected = T_now.numpy() + theta * (T_target.numpy() - T_now.numpy())
        np.testing.assert_allclose(bt.relax_top(T_now, T_target, dt, tau), expected, rtol=1e-6)
    np.testing.assert_array_equal(bt.relax_top(T_now, T_target, 5.0, 0.0), T_target)


def test_relax_top_caps_fraction_per_step() -> None:
    """Long steps move at most max_fraction of the way; short ones are not capped."""
    T_now, T_target = tf.constant([250.0]), tf.constant([260.0])
    long = bt.relax_top(T_now, T_target, 10.0, 10.0, 0.1)  # 1 - e^-1 = 0.63 -> 0.1
    np.testing.assert_allclose(long, [251.0], rtol=1e-6)
    short = bt.relax_top(T_now, T_target, 1.0, 100.0, 0.1)  # 0.00995, below the cap
    np.testing.assert_allclose(short, [250.0 + 10 * (1 - np.exp(-0.01))], rtol=1e-6)


def _run_nunatak(run_dir, *overrides) -> dict:
    """Short nunatak run (flat ice surface, fixed seed); all saved records."""
    cmd = [
        sys.executable, "-c",
        "import sys; from igm.igm_run import main; sys.argv[0] = 'igm_run'; main()",
        "+experiment=nunatak", *CPU_ONLY,
        "processes.iceflow.unified.nbit_init=50",
        "processes.time.save=10.0",
        "processes.bedrock_thermal.spinup_years=20000.0",
        f"hydra.run.dir={run_dir}", *overrides,
    ]
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    with Dataset(run_dir / cfg.outputs.write_ncdf.output_file) as nc:
        out = {v: np.asarray(nc.variables[v][:]) for v in
               ("time", "T", "T_rock", "T_bed", "q_rock", "thk", "usurf")}
    for v in ("T", "T_rock", "T_bed", "q_rock"):
        assert np.isfinite(out[v]).all(), v
    out["cfg"] = cfg
    out["T_base"] = out["T"][:, 0]  # basal ice temperature (K), all records
    out["ice"] = out["thk"][-1] > cfg.processes.iceflow.physics.thr_ice_thk
    return out


@pytest.mark.slow
def test_igm_run_nunatak_continuity_without_lag(tmp_path) -> None:
    """With coupling_time = 0 the rock top is the basal ice temperature."""
    out = _run_nunatak(
        tmp_path, "processes.time.end=20.0", "processes.bedrock_thermal.coupling_time=0.0"
    )
    ice = out["ice"]
    np.testing.assert_allclose(out["T_bed"][-1][ice], out["T_base"][-1][ice], atol=1e-3)

    # Exposed summit takes the air temperature; rock warms with depth
    c = ice.shape[0] // 2
    assert not ice[c, c]
    assert (np.diff(out["T_rock"][-1][:, c, c]) < 0).all()


@pytest.mark.slow
def test_igm_run_nunatak_lagged_coupling(tmp_path) -> None:
    """
    With the default coupling_time tau, the rock top lags the basal ice
    temperature, so continuity holds only where the target stands still:

    * ice-free rock: the air temperature, fixed, exactly;
    * ice whose base changes slowly (rate r) between the last two records,
      after >= 5 lags: to 0.05 K plus the lag offset of a ramp, r * lag
      (lag = tau, or dt / max_coupling_fraction where that cap binds);
    * elsewhere the relaxed value is a weighted mean of past targets, so it
      stays within the range the basal temperature went through.
    """
    out = _run_nunatak(tmp_path, "processes.time.end=500.0")
    cfg, ice = out["cfg"], out["ice"]
    cfg_r = cfg.processes.bedrock_thermal
    tau = float(cfg_r.coupling_time)
    lag = max(tau, float(cfg.processes.time.step_max) / float(cfg_r.max_coupling_fraction))
    assert tau > 0.0 and out["time"][-1] >= 5 * lag

    c_in = cfg.inputs.nunatak
    T_air = (c_in.T_sea_level - c_in.lapse_rate * out["usurf"][-1]
             + cfg.processes.bedrock_thermal.surface_T_offset
             + cfg.processes.enthalpy.thermal.T_pmp_ref)
    np.testing.assert_allclose(out["T_bed"][-1][~ice], T_air[~ice], atol=1e-3)

    T_base, T_bed = out["T_base"], out["T_bed"][-1]
    rate = np.abs(T_base[-1] - T_base[-2]) / (out["time"][-1] - out["time"][-2])
    steady = ice & (rate < 1e-3)  # K/yr
    assert steady.sum() > 0.9 * ice.sum()  # the check covers most of the bed
    tol = 0.05 + 1.5 * rate * lag  # 1.5: margin, the rate is from two records
    assert (np.abs(T_bed - T_base[-1]) <= tol)[steady].all()

    moving = ice & ~steady
    lo, hi = T_base.min(axis=0) - 0.1, T_base.max(axis=0) + 0.1
    assert ((T_bed >= lo) & (T_bed <= hi))[moving].all()
