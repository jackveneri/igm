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


def test_zero_step_is_a_no_op() -> None:
    st = _state(np.zeros((4, 4)), 100.0)
    st.T_rock = tf.fill(st.z_rock.shape, 250.0)
    bt.step(_cfg(), st, tf.fill((4, 4), 250.0), 0.0)
    assert np.isfinite(st.T_rock.numpy()).all()


@pytest.mark.slow
def test_igm_run_nunatak(tmp_path) -> None:
    """Short coupled nunatak run: finite, and the rock top follows the ice base."""
    cmd = [
        sys.executable, "-c",
        "import sys; from igm.igm_run import main; sys.argv[0] = 'igm_run'; main()",
        "+experiment=nunatak", *CPU_ONLY,
        "processes.iceflow.unified.nbit_init=50",
        "processes.time.end=20.0", "processes.time.save=10.0",
        "processes.bedrock_thermal.spinup_years=20000.0",
        f"hydra.run.dir={tmp_path}",
    ]
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    cfg = OmegaConf.load(tmp_path / ".hydra" / "config.yaml")
    with Dataset(tmp_path / cfg.outputs.write_ncdf.output_file) as nc:
        out = {v: np.asarray(nc.variables[v][-1]) for v in
               ("T", "T_rock", "T_bed", "q_rock", "thk", "topg", "usurf")}
    for v in ("T", "T_rock", "q_rock"):
        assert np.isfinite(out[v]).all(), v

    ice = out["thk"] > 1.0
    np.testing.assert_allclose(out["T_bed"][ice], out["T"][0][ice], atol=0.5)
    # Exposed summit takes the air temperature; rock warms with depth
    c = out["thk"].shape[0] // 2
    assert not ice[c, c]
    assert (np.diff(out["T_rock"][:, c, c]) < 0).all()
