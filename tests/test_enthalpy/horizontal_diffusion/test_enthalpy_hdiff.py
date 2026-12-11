#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Unit tests for the `enthalpy_hdiff` user module (terrain-following)."""

import importlib
import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from omegaconf import OmegaConf

# User modules are not part of the igm package: load it by path, as igm_run does
_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "user", "code", "processes", "enthalpy_hdiff", "enthalpy_hdiff.py",
)
_spec = importlib.util.spec_from_file_location("enthalpy_hdiff", _PATH)
hdiff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hdiff)

compute_horizontal_diffusion = hdiff.compute_horizontal_diffusion
compute_layer_geometry = hdiff.compute_layer_geometry
compute_vertical_diffusivity_factor = hdiff.compute_vertical_diffusivity_factor
update_horizontal_diffusion = hdiff.update_horizontal_diffusion

dtype = tf.float32
KAPPA = 2.1 / (910.0 * 2009.0)  # m^2 s^-1
SPY = 31556926.0
THR = 0.1
E_COLD = 1.0e5  # well below E_pmp below


def _geometry(nz, ny, nx, dx, thk, usurf):
    zeta = tf.linspace(0.0, 1.0, nz)
    return compute_layer_geometry(
        zeta, tf.constant(thk, dtype), tf.constant(usurf, dtype), tf.constant(dx), THR
    )


def _tendency(E, geom, dx, slope_correction, E_pmp=None, taper_dt=1.0):
    z, Sx_f, Sy_f, Sx, Sy, ice = geom
    thk = (z[-1] - z[0]).numpy()
    if E_pmp is None:
        E_pmp = tf.fill(E.shape, 1.0e9)
    return compute_horizontal_diffusion(
        E, E_pmp, z, tf.constant(thk), Sx_f, Sy_f, Sx, Sy, ice,
        tf.constant(dx), KAPPA, 0.1, THR, slope_correction, tf.constant(taper_dt),
    )


@pytest.mark.parametrize("slope_correction", [False, True])
def test_uniform_field_is_stationary(slope_correction) -> None:
    """A uniform enthalpy has zero tendency, even with sloping layers."""
    nz, ny, nx, dx = 6, 8, 9, 50.0
    x = np.arange(nx) * dx
    thk = np.tile(200.0 + 0.5 * x, (ny, 1))
    usurf = np.tile(2000.0 + 0.3 * x, (ny, 1)) + thk * 0
    geom = _geometry(nz, ny, nx, dx, thk, usurf)
    E = tf.fill((nz, ny, nx), E_COLD)
    np.testing.assert_allclose(_tendency(E, geom, dx, slope_correction), 0.0, atol=1e-12)


def test_conservation_with_irregular_margin() -> None:
    """Sum of H * dE/dt over ice cells vanishes on every layer (zero margin flux)."""
    nz, ny, nx, dx = 5, 12, 14, 100.0
    rng = np.random.default_rng(0)
    thk = 300.0 * rng.random((ny, nx))
    thk[thk < 80.0] = 0.0  # ragged, partly disconnected ice mask
    usurf = 1500.0 + thk
    geom = _geometry(nz, ny, nx, dx, thk, usurf)
    E = tf.constant(E_COLD + 2.0e4 * rng.random((nz, ny, nx)), dtype)
    tend = _tendency(E, geom, dx, slope_correction=False).numpy()
    H = np.maximum(thk, THR)
    ice = thk > THR
    assert np.abs(tend[:, ~ice]).max() == 0.0
    budget = (H[None] * tend).sum(axis=(1, 2))
    scale = (H[None] * np.abs(tend)).sum(axis=(1, 2)).max()
    np.testing.assert_allclose(budget / scale, 0.0, atol=1e-5)


def test_gaussian_decay_matches_analytic() -> None:
    """Flat slab: a 2D Gaussian spreads as sigma^2 + 2 kappa t."""
    nz, n, dx = 4, 61, 10.0
    sigma, A = 50.0, 1.0e4
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    thk = np.full((n, n), 500.0)
    geom = _geometry(nz, n, n, dx, thk, thk + 1000.0)
    G = A * np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    E = tf.constant(E_COLD + np.broadcast_to(G, (nz, n, n)), dtype)

    t_years, n_sub = 50.0, 200
    dt = t_years * SPY / n_sub
    assert 4 * KAPPA * dt / dx**2 < 1.0
    for _ in range(n_sub):
        E = E + dt * _tendency(E, geom, dx, slope_correction=True, taper_dt=dt)

    s2 = sigma**2 + 2 * KAPPA * t_years * SPY
    peak_expected = A * sigma**2 / s2
    peak = E[1, n // 2, n // 2].numpy() - E_COLD
    np.testing.assert_allclose(peak, peak_expected, rtol=0.02)


def test_slope_terms_on_tilted_slab() -> None:
    """
    Tilted slab of uniform thickness, E = a z^2 (true elevation z).
    The Cartesian Laplacian is 2a (purely vertical). The implicit vertical
    term supplies K (1 + S^2) 2a, so the explicit terms must give -2 a K S^2.
    Without slope correction, diffusion along the tilted layers is wrong.
    """
    nz, ny, nx, dx, S = 11, 6, 16, 100.0, 0.3
    x = np.arange(nx) * dx
    thk = np.full((ny, nx), 400.0)
    usurf = np.tile(3000.0 - S * x, (ny, 1))
    geom = _geometry(nz, ny, nx, dx, thk, usurf)
    z = geom[0].numpy()
    a = 1.0e-3
    E = tf.constant(E_COLD + a * (z - z.min()) ** 2, dtype)

    tend = _tendency(E, geom, dx, slope_correction=True).numpy()
    interior = tend[1:-1, :, 1:-1]  # away from the zero-flux domain edges
    np.testing.assert_allclose(interior, -2 * a * KAPPA * S**2, rtol=2e-2)

    factor = compute_vertical_diffusivity_factor(geom[3], geom[4]).numpy()
    np.testing.assert_allclose(factor[:, :, 1:-1], 1 + S**2, rtol=1e-5)

    # Along-layer diffusion sees d2E/dx2|zeta = 2 a S^2 > 0: with the plain
    # vertical term the total becomes 2aK (1 + S^2), i.e. a spurious +2aKS^2.
    tend_flat = _tendency(E, geom, dx, slope_correction=False).numpy()
    np.testing.assert_allclose(
        tend_flat[1:-1, :, 1:-1], 2 * a * KAPPA * S**2, rtol=2e-2
    )


def test_base_mixed_flux_on_tilted_slab() -> None:
    """
    E varying along x only, on a tilted slab: term (B) carries
    -K S . grad E up through the first layer interface. That heat enters the
    first inner node and is not taken from the base node (held by the BC),
    so it is part of the basal heat flux.
    """
    nz, ny, nx, dx, S, a = 6, 5, 12, 100.0, 0.3, 2.0
    x = np.arange(nx) * dx
    thk = np.full((ny, nx), 400.0)
    usurf = np.tile(3000.0 - S * x, (ny, 1))
    geom = _geometry(nz, ny, nx, dx, thk, usurf)
    E = tf.constant(np.broadcast_to(E_COLD + a * x, (nz, ny, nx)), dtype)
    z, Sx_f, Sy_f, Sx, Sy, ice = geom
    args = (E, tf.fill(E.shape, 1.0e9), z, tf.constant(thk, dtype), Sx_f, Sy_f,
            Sx, Sy, ice, tf.constant(dx), KAPPA, 0.1, THR)
    tend, F = compute_horizontal_diffusion(*args, True, tf.constant(1.0), True)
    # Layer slope -S, dE/dx = a: upward (B) flux K (-S) a
    np.testing.assert_allclose(F.numpy()[:, 1:-1], -KAPPA * S * a, rtol=1e-4)
    np.testing.assert_array_equal(
        tend.numpy(), compute_horizontal_diffusion(*args, True, tf.constant(1.0)).numpy()
    )
    _, F0 = compute_horizontal_diffusion(*args, False, tf.constant(1.0), True)
    assert np.abs(F0.numpy()).max() == 0.0


def test_basal_bc_takes_off_mixed_flux(monkeypatch) -> None:
    """
    The ice receives exactly q: the imposed gradient is for q - F_B, divided
    by (1 + |S_b|^2), and the melt balance uses q - F_B; nothing under ocean.
    """
    cfg = _cfg()
    hdiff.initialize(cfg, None)
    try:
        factor = tf.fill((3, 2, 2), 1.5)
        F_B = tf.constant([[0.01, -0.02], [0.03, 0.0]])
        ocean = tf.constant([[False, False], [False, True]])

        def fake_update(c, s, E_pmp):
            s.basal_mixed_flux = F_B
            return factor

        monkeypatch.setattr(hdiff, "update_horizontal_diffusion", fake_update)
        seen = {}
        monkeypatch.setitem(
            hdiff._builtin, "compute_bc",
            lambda E, E_pmp, E_s, h, dEdz: seen.setdefault("dEdz", dEdz),
        )
        monkeypatch.setitem(
            hdiff._builtin, "compute_basal_melt_rate",
            lambda E, E_pmp, E_s, h, q, k, *a: seen.setdefault("q", (q, k)),
        )
        vertical = importlib.import_module(hdiff._VERTICAL)
        q = tf.fill((2, 2), 0.065)
        c_over_k = 2009.0 / 2.1

        def fake_vertical(cfg, state, *args):
            vertical.compute_bc(None, None, None, None, -c_over_k * q)
            vertical.compute_basal_melt_rate(None, None, None, None, q, 2.1)

        monkeypatch.setitem(hdiff._builtin, "update_vertical", fake_vertical)
        hdiff._update_vertical(cfg, SimpleNamespace(), None, None, None, None, ocean, None)

        F_eff = np.where(ocean.numpy(), 0.0, F_B.numpy())
        np.testing.assert_allclose(
            seen["dEdz"].numpy(), -c_over_k * (0.065 - F_eff) / 1.5, rtol=1e-5
        )
        q_seen, k_seen = seen["q"]
        np.testing.assert_allclose(q_seen.numpy(), 0.065 - F_eff, rtol=1e-5)
        np.testing.assert_allclose(k_seen.numpy(), 2.1 * 1.5, rtol=1e-6)
        assert hdiff._F_mixed is None and hdiff._dEdz_mixed is None
    finally:
        monkeypatch.undo()
        hdiff.finalize(cfg, None)


@pytest.mark.parametrize("wet", [False, True])
def test_ice_receives_exactly_q_through_builtin_solve(wet) -> None:
    """
    Column energy budget through the real built-in vertical solve, hooked:
    on a tilted slab with enthalpy varying along the layers (so term (B)
    brings part of the basal heat in), the ice gains q dt in total, through
    the Neumann gradient (dry, cold base) or as conduction plus melt
    (wet base held at pmp), less what leaves through the surface.
    """
    from igm.processes.iceflow.vertical.utils import compute_zetas

    rho, c, k, L = 910.0, 2009.0, 2.1, 3.34e5
    nz, ny, nx, dx, S, dt_yr, q = 11, 5, 24, 100.0, 0.3, 10.0, 0.065
    cfg = OmegaConf.create({"processes": {
        "enthalpy_hdiff": {"slope_correction": True, "max_substeps": 200},
        "enthalpy": {
            "thermal": {"k_ice": k, "c_ice": c, "K_ratio": 0.1, "L_ice": L,
                        "T_ref": 223.15, "T_min": 200.0},
            "solver": {"correct_w_for_melt": True, "override_basal_at_pmp": False,
                       "allow_basal_refreezing": True},
        },
        "iceflow": {"physics": {"ice_density": rho, "thr_ice_thk": THR}},
    }})
    zeta, _, dzeta = compute_zetas(nz, 0.25)
    x = np.arange(nx) * dx
    thk = np.full((ny, nx), 400.0, np.float32)
    usurf = np.tile(3000.0 - S * x, (ny, 1)).astype(np.float32)
    E_pmp_v = c * 50.0
    # Cold ice, enthalpy varying along x below the two top nodes
    f = np.clip(1.0 - zeta.numpy() / zeta.numpy()[nz - 3], 0.0, 1.0)
    E = E_pmp_v - 2.0e4 + 10.0 * (x - x.mean())[None, None, :] * f[:, None, None]
    E = np.broadcast_to(E, (nz, ny, nx)).copy()
    h = np.zeros((ny, nx), np.float32)
    if wet:
        E[0], h[:] = E_pmp_v, 1.0
    st = SimpleNamespace(
        E=tf.constant(E, dtype), thk=tf.constant(thk), usurf=tf.constant(usurf),
        dx=tf.constant(dx), dt=tf.constant(dt_yr),
        U=tf.zeros((nz, ny, nx)), W=tf.zeros((nz, ny, nx)),
        basal_melt_rate=tf.zeros((ny, nx)), basal_heat_flux=tf.fill((ny, nx), q),
        h_water_till=tf.constant(h),
        iceflow=SimpleNamespace(discr_v=SimpleNamespace(enthalpy=SimpleNamespace(
            zeta=zeta, dzeta=dzeta[:, None, None], V_U_to_E=tf.eye(nz)))),
    )
    E0 = E.astype(np.float64)
    solver = importlib.import_module(hdiff._SOLVER)
    hdiff.initialize(cfg, None)
    try:
        solver.update_vertical(
            cfg, st, tf.zeros((nz, ny, nx)), tf.zeros((ny, nx)),
            tf.fill((nz, ny, nx), E_pmp_v), st.E[-1], tf.zeros((ny, nx), tf.bool),
            tf.zeros((ny, nx)),
        )
    finally:
        hdiff.finalize(cfg, None)
    E1 = st.E.numpy().astype(np.float64)
    F_B = st.basal_mixed_flux.numpy()
    assert np.abs(F_B).max() > 0.02 * q  # (B) carries a real part of q

    dz = dzeta.numpy()[:, None, None] * thk[None].astype(np.float64)
    gain = rho * (0.5 * (dz[:-1] + dz[1:]) * (E1[1:-1] - E0[1:-1])).sum(axis=0)
    # Out through the (cold) top interface, with its (1 + S^2) factor
    top = rho * k / (rho * c) * (1 + S * S) * (E1[-2] - E1[-1]) / dz[-1]
    melt = st.basal_melt_rate.numpy() / SPY * rho * L  # E[0] at pmp: omega = 0
    dt = dt_yr * SPY
    residual = (gain + dt * (top + melt) - dt * q).sum() / (dt * q * ny * nx)
    assert abs(residual) < 1e-3, residual
    if wet:
        assert np.abs(melt).max() > 0.0


def _cfg():
    return OmegaConf.create(
        {
            "processes": {
                "enthalpy_hdiff": {"slope_correction": True, "max_substeps": 50},
                "enthalpy": {
                    "thermal": {"k_ice": 2.1, "c_ice": 2009.0, "K_ratio": 0.1},
                },
                "iceflow": {"physics": {"ice_density": 910.0, "thr_ice_thk": THR}},
            }
        }
    )


def test_update_horizontal_diffusion_substeps() -> None:
    """One time step sub-cycles stably and returns the vertical factor."""
    nz, n, dx = 5, 20, 10.0
    cfg = _cfg()
    rng = np.random.default_rng(1)
    E0 = tf.constant(E_COLD + 1e4 * rng.random((nz, n, n)), dtype)
    thk = tf.constant(np.full((n, n), 300.0), dtype)
    state = SimpleNamespace(
        E=E0,
        thk=thk,
        usurf=thk + 1000.0,
        dx=tf.constant(dx),
        dt=tf.constant(20.0),  # 4 kappa dt / dx^2 ~ 2.9 -> 4 sub-steps
        iceflow=SimpleNamespace(
            discr_v=SimpleNamespace(
                enthalpy=SimpleNamespace(zeta=tf.linspace(0.0, 1.0, nz))
            )
        ),
    )
    E_pmp = tf.fill((nz, n, n), 1.0e9)

    K_scale = update_horizontal_diffusion(cfg, state, E_pmp)
    E1 = state.E.numpy()
    assert np.isfinite(E1).all()
    # Explicit diffusion is stable: the interior field gets smoother
    assert E1[1:-1].std() < E0.numpy()[1:-1].std()
    # Flat slab: no extra vertical diffusivity
    np.testing.assert_allclose(K_scale.numpy(), 1.0)

    # Without slope correction there is no vertical factor
    cfg.processes.enthalpy_hdiff.slope_correction = False
    assert update_horizontal_diffusion(cfg, state, E_pmp) is None


def test_hooks_install_scale_and_restore(monkeypatch) -> None:
    """initialize hooks the built-in solver where it calls, finalize restores it."""
    solver = importlib.import_module(hdiff._SOLVER)
    vertical = importlib.import_module(hdiff._VERTICAL)
    orig_update, orig_diff = solver.update_vertical, vertical.compute_diffusivity

    with pytest.raises(ValueError):
        hdiff.initialize(OmegaConf.create({"processes": {"iceflow": {}}}), None)

    cfg = _cfg()
    hdiff.initialize(cfg, None)
    try:
        assert solver.update_vertical is hdiff._update_vertical
        assert vertical.compute_diffusivity is hdiff._compute_diffusivity

        # The wrapped vertical solve sees the scaled diffusivity, and only it
        factor = tf.fill((3, 2, 2), 1.5)
        calls = []
        monkeypatch.setattr(
            hdiff, "update_horizontal_diffusion", lambda c, s, E_pmp: factor
        )

        def fake_vertical(cfg, state, *args):
            calls.append(vertical.compute_diffusivity(
                tf.zeros((4, 2, 2)), tf.ones((4, 2, 2)), 2.1, 910.0, 2009.0, 0.1
            ))

        monkeypatch.setitem(hdiff._builtin, "update_vertical", fake_vertical)
        hdiff._update_vertical(cfg, None, *([None] * 6))
        K_plain = orig_diff(
            tf.zeros((4, 2, 2)), tf.ones((4, 2, 2)), 2.1, 910.0, 2009.0, 0.1
        )
        np.testing.assert_allclose(calls[0].numpy(), 1.5 * K_plain.numpy())
        assert hdiff._K_scale is None
    finally:
        monkeypatch.undo()
        hdiff.finalize(cfg, None)

    assert solver.update_vertical is orig_update
    assert vertical.compute_diffusivity is orig_diff

