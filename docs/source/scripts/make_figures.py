#!/usr/bin/env python3
"""
Build the figures of the documentation from a fully SYNTHETIC observation.

No real data are used anywhere in the documentation. The synthetic file contains:
  - a non-flat bandpass and Gaussian noise (128 channels, 1350-1478 MHz, 64 us, 8 bit, 30 s);
  - a gain step (all channels x0.8 between 8.0 and 9.2 s);
  - red common-mode noise coupled with a channel-dependent gain;
  - a 50 Hz periodic signal (1 ms pulses, all channels);
  - radar-like trains of broadband DM-0 pulses at 5, 15 and 25 s (the one at 15 s in the lower half of the band);
  - an impulsive narrow-band channel and a block of noisy channels;
  - two injected FRBs: DM 300, 1 ms at 15.05 s (right after a radar train) and DM 150, 2 ms at 10.3 s.

Usage (from the repository root):
  python3 docs/source/scripts/make_figures.py WORKDIR
Writes the PNG files into docs/source/_static/ and a small JSON with the numbers quoted in the text.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from frbclean import minisearch as ms  # noqa: E402
from frbclean.sigproc import write_header  # noqa: E402

KDM = 4.148808e3
TS, NCH, DUR = 64e-6, 128, 30.0
FCH1, FOFF = 1477.5, -1.0
FRBS = [(15.05, 300.0, 0.001, 0.9), (10.3, 150.0, 0.002, 0.5)]   # (t0, DM, FWHM, amplitude per channel [sigma])
RADAR = [(5.0, slice(None)), (15.0, slice(64, None)), (25.0, slice(None))]
STATIC = ROOT / "docs" / "source" / "_static"


def red(n, rng, fmin=0.2):
    w = rng.standard_normal(n)
    F = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, TS)
    F *= 1.0 / np.maximum(f, fmin) ** 0.5
    F[0] = 0
    x = np.fft.irfft(F, n)
    return x / x.std()


def make(path, seed=1):
    rng = np.random.default_rng(seed)
    n = int(DUR / TS)
    freqs = FCH1 + FOFF * np.arange(NCH)
    mu = 120 + 15 * np.cos(np.linspace(0, 3.5, NCH))
    sig = 14 + 4 * np.sin(np.linspace(0, 3, NCH))
    sig[[88, 89, 90, 91]] *= 3.0                      # noisy block
    g_cm = 1.0 + 0.5 * np.sin(np.linspace(0, 2.5, NCH))
    cm = 0.15 * red(n, rng) + 0.03 * rng.standard_normal(n)
    items = [("HEADER_START", None), ("source_name", "SYNTHETIC"), ("telescope_id", 0), ("machine_id", 0),
             ("data_type", 1), ("fch1", FCH1), ("foff", FOFF), ("nchans", NCH), ("nbits", 8), ("nifs", 1),
             ("tstart", 60000.0), ("tsamp", TS), ("HEADER_END", None)]
    with open(path, "wb") as fo:
        fo.write(write_header(items))
        for s0 in range(0, n, 100000):
            k = min(100000, n - s0)
            t = (s0 + np.arange(k) + 0.5) * TS
            z = rng.standard_normal((k, NCH)).astype(np.float32)
            z += (cm[s0:s0 + k, None] * g_cm[None, :]).astype(np.float32)
            z += (0.35 * (np.mod(t, 0.02) < 0.001))[:, None].astype(np.float32)          # 50 Hz
            for t0, sl in RADAR:                                                         # radar trains
                for j in range(6):
                    m = np.abs(t - (t0 + 0.003 * j)) < 2.5e-4
                    z[m, sl] += 6.0
            sp = rng.random(k) < 2e-3                                                    # impulsive channel
            z[sp, 40] += 8.0
            for t0, dm, w, a in FRBS:
                dd = KDM * dm * (freqs ** -2 - freqs.max() ** -2)
                for c in range(NCH):
                    m = np.abs(t - t0 - dd[c]) < 5 * w
                    if m.any():
                        z[m, c] += a * np.exp(-0.5 * ((t[m] - t0 - dd[c]) / (w / 2.3548)) ** 2)
            x = mu + sig * z
            gm = (t >= 8.0) & (t < 9.2)                                                  # gain step
            x[gm] *= 0.8
            fo.write(np.clip(np.rint(x), 0, 255).astype(np.uint8).tobytes())


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "docs_work").resolve()
    work.mkdir(parents=True, exist_ok=True)
    STATIC.mkdir(parents=True, exist_ok=True)
    src = work / "synthetic_processed.fil"
    if not src.exists():
        make(src)
    out = work / "clean" / "synthetic_processed.fil"
    if not out.exists():
        run([sys.executable, ROOT / "tools" / "rfi_pipeline.py", src, out, "--keep", "--force"])
    diag = Path(str(out) + ".pipeline")
    steps = [src] + [diag / f"synthetic_processed.step{k}.fil" for k in (1, 2, 3)] + [out]
    labels = ["original", "step 1", "step 2", "step 3", "step 4"]
    pd = [sys.executable, ROOT / "tools" / "plot_dynspec.py", "--lang", "en"]
    run(pd + steps + ["--labels"] + labels + ["--start", 14.98, "--window", 200, "--dm", 0, "--tres", 0.5,
                                              "--nchan", 64, "--own-scale", "-o", STATIC / "steps_dm0.png"])
    run(pd + [src, out, "--labels", "original", "after step 4", "--start", 15.02, "--window", 80, "--dm", 300,
              "--tres", 0.25, "--nchan", 64, "--units", "sigma", "-o", STATIC / "frb_dm300.png"])
    run(pd + [src, out, "--labels", "original", "after step 4", "--start", 7.0, "--window", 3500, "--dm", 0,
              "--tres", 5, "--nchan", 64, "--own-scale", "-o", STATIC / "gainstep_dm0.png"])
    # single-pulse search (CPU, simplified) before and after
    numbers = {}
    for tag, path in (("original", src), ("step 4", out)):
        _, cl = ms.run(path, 25, 400, thresh=7, max_width=64, tol=16)
        frb = [c for c in cl if any(abs(c["t"] - f[0]) < 0.05 and abs(c["dm"] - f[1]) < 0.3 * f[1] for f in FRBS)]
        numbers[tag] = dict(candidates=len(cl), false=len(cl) - len(frb),
                            frb_snr=sorted(round(float(c["snr"]), 1) for c in frb))
    numbers["pipeline"] = json.loads((diag / "pipeline.json").read_text())["steps"]
    (STATIC / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    print(json.dumps({k: v for k, v in numbers.items() if k != "pipeline"}, indent=2))


if __name__ == "__main__":
    main()
