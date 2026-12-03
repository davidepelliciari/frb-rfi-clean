#!/usr/bin/env python3
"""
fil_decimate.py - dynamic spectrum of a filterbank averaged in time, saved as a compact .npz.

Used to move a long observation to another machine for offline diagnostics (e.g. prototyping the
common-mode subtraction on the data before and after step 4) without copying the full filterbank.

  python3 fil_decimate.py obs.fil obs_4ms.npz --factor 250
  python3 fil_decimate.py obs.fil part.npz --factor 250 --start 0 --duration 300

The .npz contains:
  data      (n_out, nchans) float16   block mean minus the per-channel median `offset`
  offset    (nchans,)       float32   per-channel median of the block means
  freqs     (nchans,)       float64   channel frequencies [MHz]
  tsamp     float  sampling of `data` [s]  (= factor * tsamp of the file)
  t0        float  time of the first output sample from the start of the file [s]
  header    str    the filterbank header (repr of a dict)
The values are those of the file (counts); float16 keeps ~1e-3 relative precision around the offset.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rfine.sigproc import Filterbank  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fil")
    p.add_argument("out")
    p.add_argument("--factor", type=int, required=True, help="samples averaged into one output sample")
    p.add_argument("--start", type=float, default=0.0, help="start time [s]")
    p.add_argument("--duration", type=float, default=None, help="duration [s] (default: to the end)")
    a = p.parse_args(argv)

    fb = Filterbank(a.fil)
    f = int(a.factor)
    s0 = int(round(a.start / fb.tsamp))
    s1 = fb.nsamp if a.duration is None else min(fb.nsamp, s0 + int(round(a.duration / fb.tsamp)))
    n_out = (s1 - s0) // f
    out = np.empty((n_out, fb.nchans), np.float32)
    per = max(1, (2 ** 25 // (fb.nchans * 4)) // f) * f          # ~32 MB of float32 per block
    i = 0
    for s, blk in fb.blocks(per, s0, s0 + n_out * f):
        m = len(blk) // f
        out[i:i + m] = blk[:m * f].reshape(m, f, fb.nchans).mean(axis=1, dtype=np.float64)
        i += m
    offset = np.median(out, axis=0).astype(np.float32)
    np.savez(a.out, data=(out - offset).astype(np.float16), offset=offset, freqs=fb.freqs,
             tsamp=fb.tsamp * f, t0=s0 * fb.tsamp, header=repr(fb.header))
    print(f"{a.out}: {n_out} x {fb.nchans}, tsamp {fb.tsamp * f * 1e3:.3f} ms, "
          f"{Path(a.out).stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
