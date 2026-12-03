#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
End-to-end run of the `enthalpy_hdiff` user module through `igm_run`.

Runs a short coupled simulation (iceflow + enthalpy + hydrology) on a
synthetic tilted glacier with the user module listed, and once more with it
removed from the config (`~processes.enthalpy_hdiff`), and checks that it is
loaded from `user/code/processes`, stays finite and physical, and changes
the enthalpy field.

`igm_run` runs in a subprocess so it gets a fresh TensorFlow runtime. On
macOS it runs on CPU (`core.hardware.visible_gpus=[]`), since TF-Metal fails
in the iceflow optimizer; once another test has initialised TF on the GPU,
it can no longer be hidden in-process. Elsewhere it uses the GPU, so GPU
memory is allocated on demand: otherwise the pytest process, which ran the
other TF tests, holds nearly all of it and the subprocess runs out.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
from netCDF4 import Dataset
from omegaconf import OmegaConf

pytestmark = pytest.mark.slow

HERE = os.path.dirname(os.path.abspath(__file__))

# Read by TF when it first initialises the GPU, i.e. after collection, so it
# also applies to the TF tests in this pytest process (and the subprocess).
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
CPU_ONLY = ["core.hardware.visible_gpus=[]"] if sys.platform == "darwin" else []


def _run(run_dir, enabled: bool) -> dict:
    cmd = [
        sys.executable,
        "-c",
        "import sys; from igm.igm_run import main; sys.argv[0] = 'igm_run'; main()",
        "+experiment=params",
        *CPU_ONLY,
        "processes.iceflow.unified.nbit_init=50",
        f"hydra.run.dir={run_dir}",
    ] + ([] if enabled else ["~processes.enthalpy_hdiff"])
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    with Dataset(run_dir / "results.nc") as nc:
        out = {v: np.asarray(nc.variables[v][:]) for v in ("E", "T", "thk")}
    out["cfg"] = cfg
    return out


def test_igm_run_with_horizontal_diffusion(tmp_path) -> None:
    on = _run(tmp_path / "on", enabled=True)
    off = _run(tmp_path / "off", enabled=False)

    cfg_hd = on["cfg"].processes.enthalpy_hdiff
    assert cfg_hd.slope_correction is True
    assert cfg_hd.max_substeps == 20
    assert "enthalpy_hdiff" not in off["cfg"].processes

    # Finite and physical temperatures in the ice
    assert np.isfinite(on["E"]).all() and np.isfinite(on["T"]).all()
    ice = on["thk"][-1] > 1.0
    T_ice = on["T"][-1][:, ice]
    assert T_ice.min() > 240.0 and T_ice.max() <= 273.2

    # Horizontal diffusion changes the enthalpy field
    dE = np.abs(on["E"][-1] - off["E"][-1])[:, ice]
    assert dE.max() > 1.0  # J kg^-1
