"""The output of every step must not depend on the number of processes (--nproc)."""
import filecmp
import json

import numpy as np
import pytest

from rfine.clean import CleanConfig, run_clean
from rfine.commonmode import run_commonmode
from rfine.impulses import run_impulses
from rfine.periodic import run_periodic
from rfine.sigproc import write_header

KDM = 4.148808e3


def _make(path, seed=3, dur=12.0, ts=128e-6, nch=64):
    """Synthetic 8-bit file with what every step acts on: gain step, impulsive channel, radar-like broadband
    pulses, a 50-Hz train, red common-mode noise and a dispersed burst."""
    rng = np.random.default_rng(seed)
    n = int(dur / ts)
    freqs = 1446.0 - 1.0 * np.arange(nch)
    t = (np.arange(n) + 0.5) * ts
    z = rng.standard_normal((n, nch)).astype(np.float32)
    w = np.cumsum(rng.standard_normal(n)) * 0.01
    z += ((w - np.convolve(w, np.ones(2001) / 2001, "same")) * 3)[:, None].astype(np.float32) * np.linspace(0.6, 1.4, nch)[None, :]
    z += (0.4 * (np.mod(t, 0.02) < 0.001))[:, None]
    for t0 in (2.0, 6.5, 10.0):
        z[np.abs(t - t0) < 5e-4] += 6.0
    z[rng.random(n) < 2e-3, 20] += 8.0
    for i, t0 in enumerate((1.3, 3.0, 5.2, 7.4, 9.1, 11.0)):  # short bursts of extra noise, each in other channels
        m = (t > t0) & (t < t0 + 0.02)
        ch = np.arange(4) + 8 * i + 2
        z[np.ix_(m, ch)] += 3.0 * rng.standard_normal((int(m.sum()), ch.size)).astype(np.float32)
    d = KDM * 300 * (freqs ** -2 - freqs.max() ** -2)
    for c in range(nch):
        z[:, c] += 1.2 * np.exp(-0.5 * ((t - 4.3 - d[c]) / 8e-4) ** 2)
    x = 120 + 14 * z
    x[(t > 8.0) & (t < 8.7)] *= 0.85
    items = [("HEADER_START", None), ("source_name", "T"), ("telescope_id", 0), ("machine_id", 0), ("data_type", 1),
             ("fch1", float(freqs[0])), ("foff", -1.0), ("nchans", nch), ("nbits", 8), ("nifs", 1), ("tstart", 60000.0),
             ("tsamp", ts), ("HEADER_END", None)]
    with open(path, "wb") as f:
        f.write(write_header(items))
        f.write(np.clip(np.rint(x), 0, 255).astype(np.uint8).tobytes())


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    d = tmp_path_factory.mktemp("par")
    _make(d / "in.fil")
    return d


def _same(a, b):
    assert filecmp.cmp(a, b, shallow=False), f"{a} and {b} differ"


def test_step1_nproc(chain):
    cfg = CleanConfig(chunk=1.0)
    s1 = run_clean(chain / "in.fil", chain / "s1_1.fil", cfg, verbose=False, nproc=1)
    s2 = run_clean(chain / "in.fil", chain / "s1_3.fil", cfg, verbose=False, nproc=3)
    _same(chain / "s1_1.fil", chain / "s1_3.fil")
    assert s1["frac_cells_replaced"] == s2["frac_cells_replaced"] > 0
    assert s1["changepoints_s"] == s2["changepoints_s"]


def test_step2_nproc(chain):
    run_periodic(chain / "s1_1.fil", chain / "s2_1.fil", verbose=False, nproc=1)
    run_periodic(chain / "s1_1.fil", chain / "s2_3.fil", verbose=False, nproc=3)
    _same(chain / "s2_1.fil", chain / "s2_3.fil")
    a = json.loads((chain / "s2_1.fil.periodic.json").read_text())
    assert a["n_lines_before"] > 0


def test_step3_nproc(chain):
    from rfine.impulses import ImpulseConfig
    cfg = ImpulseConfig(block=1.0)
    s1 = run_impulses(chain / "s2_1.fil", chain / "s3_1.fil", cfg, verbose=False, nproc=1)
    s2 = run_impulses(chain / "s2_1.fil", chain / "s3_3.fil", cfg, verbose=False, nproc=3)
    _same(chain / "s3_1.fil", chain / "s3_3.fil")
    assert s1["removed"] == s2["removed"] > 0
    assert s1["protected_events"] == s2["protected_events"]


def test_step4_nproc(chain):
    from rfine.commonmode import CommonModeConfig
    cfg = CommonModeConfig(block=1.0)
    s1 = run_commonmode(chain / "s3_1.fil", chain / "s4_1.fil", cfg, verbose=False, nproc=1)
    s2 = run_commonmode(chain / "s3_1.fil", chain / "s4_3.fil", cfg, verbose=False, nproc=3)
    _same(chain / "s4_1.fil", chain / "s4_3.fil")
    assert s1["gain_median"] == s2["gain_median"]
