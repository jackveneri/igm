#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
Run an experiment of this folder through `igm_run`, with the `enthalpy_hdiff`
user module on, or removed from the config (`~processes.enthalpy_hdiff`).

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
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from omegaconf import OmegaConf

from igm.processes.iceflow.vertical.utils import compute_zetas

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"  # tests/**/*.png is git-ignored

# Read by TF when it first initialises the GPU, i.e. after collection, so it
# also applies to the TF tests in this pytest process (and the subprocess).
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
CPU_ONLY = ["core.hardware.visible_gpus=[]"] if sys.platform == "darwin" else []


def run_igm(run_dir: Path, experiment: str, enabled: bool, nbit_init: int = 50) -> dict:
    """
    Run `+experiment=<experiment>` and return its outputs and config.

    `nbit_init` is the number of iceflow iterations on the first step, from an
    untrained emulator: 50 is enough for a qualitative run, but leaves a
    spurious flow of ~0.1 m/yr where the true one is zero.
    """
    cmd = [
        sys.executable,
        "-c",
        "import sys; from igm.igm_run import main; sys.argv[0] = 'igm_run'; main()",
        f"+experiment={experiment}",
        *CPU_ONLY,
        f"processes.iceflow.unified.nbit_init={nbit_init}",
        f"hydra.run.dir={run_dir}",
    ] + ([] if enabled else ["~processes.enthalpy_hdiff"])
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    with Dataset(run_dir / cfg.outputs.write_ncdf.output_file) as nc:
        out = {v: np.asarray(nc.variables[v][:]) for v in nc.variables}
    out["cfg"] = cfg
    numerics = cfg.processes.enthalpy.numerics
    zeta, _, _ = compute_zetas(numerics.Nz, 1.0 / numerics.vert_spacing)
    out["zeta"] = zeta.numpy()  # enthalpy levels, as in the run
    return out


def write_on_off(path: Path, on: dict, off: dict, var: str = "T") -> None:
    """
    Write `var` of both runs and their difference (on - off) to netCDF,
    on the enthalpy levels `zeta`, for inspection (e.g. with ncview).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as nc:
        nt, nz, ny, nx = on[var].shape
        for name, n in (("time", nt), ("zeta", nz), ("y", ny), ("x", nx)):
            nc.createDimension(name, n)
        for name, values in (
            ("time", on["time"]), ("zeta", on["zeta"]), ("y", on["y"]), ("x", on["x"])
        ):
            nc.createVariable(name, "f4", (name,))[:] = values
        dims = ("time", "zeta", "y", "x")
        nc.createVariable(f"{var}_on", "f4", dims)[:] = on[var]
        nc.createVariable(f"{var}_off", "f4", dims)[:] = off[var]
        nc.createVariable(f"d{var}", "f4", dims)[:] = on[var] - off[var]
        nc.createVariable("thk", "f4", ("time", "y", "x"))[:] = on["thk"]
