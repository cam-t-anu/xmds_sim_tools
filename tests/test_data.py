"""SimData on synthetic runs, where the right answers are known."""
import os
import glob

import numpy as np
import pytest

from xmds_visualiser.data import SimData, DataError, QUANTITIES, parse_params
from synth import ONE_D, TWO_D


@pytest.fixture(scope="module")
def runs(synthetic, cache_home):
    os.environ["XDG_CACHE_HOME"] = cache_home
    data = os.path.join(os.path.dirname(synthetic), "data")
    return (sorted(glob.glob(os.path.join(data, "oneD", "*.h5"))),
            sorted(glob.glob(os.path.join(data, "twoD", "*.h5"))))


def test_axes_and_quantities_1d(runs):
    sim = SimData(runs[0][0])
    m = sim.meta()
    assert m["dim"] == 1 and m["nt"] == 400 and m["nz"] == 64
    assert m["t"][-1] == pytest.approx(5.0) and m["z"][-1] == pytest.approx(30.0)
    assert m["levels"] == ["+1", "0", "-1"]
    assert set(m["quantities"]) == set(QUANTITIES)
    for q in QUANTITIES:
        a = sim.zt_map(q)
        assert a.shape == (400, 64), q
        assert np.isfinite(a).any(), q
    sim.close()


def test_fields_load_only_when_asked(runs):
    sim = SimData(runs[0][0])
    sim.zt_map("E2")
    assert set(sim.reduced) == {"ER", "EI", "E2"}, "a 1D run should read only the field asked for"
    assert all(a.dtype == np.float32 for a in sim.reduced.values())
    assert sim.nbytes == 3 * 400 * 64 * 4
    sim.close()


@pytest.mark.parametrize("i", range(len(ONE_D)))
def test_efficiency_1d(runs, i):
    path = runs[0][i]
    expected = float(parse_params(path)["eff"])
    sim = SimData(path)
    assert sim.efficiency()["efficiency"] == pytest.approx(expected, rel=0.01)
    # fixed windows that bracket the pulses give the same answer
    assert sim.efficiency(1.6, 2.6)["efficiency"] == pytest.approx(expected, rel=0.01)
    sim.close()


@pytest.mark.parametrize("i", range(len(TWO_D)))
def test_efficiency_2d(runs, i):
    path = runs[1][i]
    sim = SimData(path)
    assert sim.efficiency()["efficiency"] == pytest.approx(float(parse_params(path)["eff"]), rel=0.01)
    sim.close()


def test_phase_is_blank_where_there_is_no_field(runs):
    sim = SimData(runs[0][0])
    ph = sim.zt_map("Ephase")
    assert np.isnan(ph[0]).all(), "phase before the pulse arrives should be blank"
    assert np.nanmax(np.abs(ph)) <= np.pi + 1e-6
    sim.close()


def test_missing_level_is_a_clear_error(runs):
    sim = SimData(runs[1][0])          # 2D runs here have only m_F = +1
    with pytest.raises(DataError, match="m_F=0"):
        sim.zt_map("gs", "0")
    with pytest.raises(DataError, match="out of range"):
        sim.plane("Eabs", "+1", 10_000, 0)
    sim.close()


def test_2d_cross_sections_and_transverse(runs):
    sim = SimData(runs[1][1])
    m = sim.meta()
    assert m["dim"] == 2 and m["trans"][0]["name"] == "x"
    pl = sim.plane("Eabs", "+1", 40, 0)
    assert pl.shape == (40, 24)
    line = sim.transverse("Eabs", "+1", zi=39, t_window=(2.6, 5.0))
    assert line.shape == (24,) and line.argmax() in (11, 12)          # peaked at the centre
    ph = sim.transverse("Ephase", "+1", zi=39, t_window=(2.6, 5.0))
    assert np.nanmin(np.abs(ph)) == pytest.approx(0, abs=1e-6)       # relative to the phase at the peak
    assert np.isnan(ph[0]) and np.isnan(ph[-1])                           # blank where there is no light
    gm = sim.global_max("Eabs")
    assert gm >= np.nanmax(pl)
    sim.close()


def test_2d_cache_is_reused(runs, cache_home):
    sim = SimData(runs[1][2])
    sim.zt_map("E2")
    a = sim.zt_map("E2").copy()
    sim.close()
    assert glob.glob(os.path.join(cache_home, "xmds_visualiser", "*.npz"))
    sim2 = SimData(runs[1][2])
    np.testing.assert_allclose(sim2.zt_map("E2"), a, rtol=1e-6)
    sim2.close()
