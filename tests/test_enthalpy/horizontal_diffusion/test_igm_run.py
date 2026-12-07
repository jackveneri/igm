#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""
End-to-end run of the `enthalpy_hdiff` user module through `igm_run`.

Runs a short coupled simulation (iceflow + enthalpy + hydrology) on a
synthetic tilted glacier with the user module listed, and once more with it
removed from the config, and checks that it is loaded from
`user/code/processes`, stays finite and physical, and changes the enthalpy
field. Both temperature fields and their difference (on - off) are written
to `output/test_igm_run.nc`.
"""

import numpy as np
import pytest

from .runner import HERE, run_igm, write_on_off

pytestmark = pytest.mark.slow


def test_igm_run_with_horizontal_diffusion(tmp_path) -> None:
    on = run_igm(tmp_path / "on", "params", enabled=True)
    off = run_igm(tmp_path / "off", "params", enabled=False)
    write_on_off(HERE / "output" / "test_igm_run.nc", on, off)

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
