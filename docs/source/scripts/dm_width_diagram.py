#!/usr/bin/env python3
"""
DM - width diagram of the regions where the pipeline is expected to have problems (simple model).

Model (to be verified with injection campaigns):
  sweep(DM) = 4.149 ms x DM x (f_lo^-2 - f_hi^-2), f in GHz
  - step 4 removes ~ w / sweep of a burst (signal common to many channels at the same time);
  - step 3 can remove a burst bright enough to be detected at DM 0 if w > ~0.7 sweep, or if DM < ~20
    (the dispersion veto cannot tell it from zero-DM interference).
With show_scans=True the points of the completeness-campaign scans are overplotted.

Usage: python3 dm_width_diagram.py OUT.png [--band 1350 1478] [--band 1382 1446]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

KDM_MS = 4.148808  # ms, f in GHz


def sweep_ms(dm, flo, fhi):
    return KDM_MS * dm * ((flo / 1e3) ** -2 - (fhi / 1e3) ** -2)


def panel(ax, flo, fhi, show_scans=False):
    dm = np.logspace(0, np.log10(1000), 400)
    w = np.logspace(np.log10(0.05), np.log10(100), 400)
    DM, W = np.meshgrid(dm, w)
    sw = sweep_ms(DM, flo, fhi)
    loss = np.clip(W / sw, 0, 1)                         # step 4: fraction of the signal removed
    cf = ax.contourf(DM, W, loss, levels=[0, 0.1, 0.25, 0.5, 1.0001],
                     colors=["#ffffff", "#fde0c5", "#f9b07a", "#e8603c"], alpha=0.9)
    cs = ax.contour(DM, W, loss, levels=[0.1, 0.25, 0.5], colors="#a3401f", linewidths=0.8)
    ax.clabel(cs, fmt={0.1: "10%", 0.25: "25%", 0.5: "50%"}, fontsize=8)
    # step 3: bright bursts at risk
    s3 = (W > 0.7 * sw) | (DM < 20)
    ax.contourf(DM, W, s3.astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
    ax.contour(DM, W, s3.astype(float), levels=[0.5], colors="k", linewidths=1.0, linestyles="--")
    # reference line w = sweep
    ax.plot(dm, sweep_ms(dm, flo, fhi), color="k", lw=1.4)
    xt = 4.0
    ax.text(xt, sweep_ms(xt, flo, fhi) * 1.35, "w = sweep", rotation=33, fontsize=8, ha="center")
    ax.axvline(25, color="0.35", lw=0.8, ls=":")
    ax.text(26, 0.06, "search\nDM ≥ 25", fontsize=7, color="0.3", va="bottom")
    if show_scans:
        e_dm, e_w = np.meshgrid([30, 50, 100], [2, 4, 8, 16])
        ax.scatter(e_dm, e_w, marker="o", s=28, facecolor="none", edgecolor="#1f4e9c", lw=1.2, zorder=5,
                   label="scan E (DM × width)")
        bw = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32]
        ax.scatter([250] * len(bw), bw, marker="s", s=22, color="#1f4e9c", zorder=5, label="scans B, C (DM 250)")
        dd = [30, 50, 75, 100, 150, 250, 400, 550, 700]
        ax.scatter(dd, [1] * len(dd), marker="^", s=24, color="#2b8a3e", zorder=5, label="scan D (w = 1 ms)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 1000); ax.set_ylim(0.05, 100)
    ax.set_xlabel("DM [pc cm$^{-3}$]"); ax.set_ylabel("burst width w [ms]")
    ax.set_title(f"band {flo:g}–{fhi:g} MHz ({fhi - flo:g} MHz)", fontsize=10)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    return cf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--band", nargs=2, type=float, action="append", metavar=("FLO", "FHI"))
    a = p.parse_args()
    bands = a.band or [[1350, 1478], [1382, 1446]]
    fig, axs = plt.subplots(1, len(bands), figsize=(6.2 * len(bands), 5.4), squeeze=False)
    for i, (flo, fhi) in enumerate(bands):
        cf = panel(axs[0, i], flo, fhi)
    h, l = axs[0, 0].get_legend_handles_labels()
    import matplotlib.patches as mp
    h += [mp.Patch(facecolor=c, edgecolor="none") for c in ("#fde0c5", "#f9b07a", "#e8603c")]
    l += ["step 4 removes 10–25%", "step 4 removes 25–50%", "step 4 removes > 50%"]
    h += [mp.Patch(facecolor="white", edgecolor="k", hatch="///", ls="--")]
    l += ["step 3 may remove the burst\nif it is detected at DM 0\n(w > 0.7 sweep or DM < 20)"]
    fig.legend(h, l, loc="center right", fontsize=8, frameon=False)
    fig.suptitle("Where the pipeline is expected to lose bursts (model: loss ≈ w / sweep)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.8, 0.95))
    fig.savefig(a.out, dpi=150)
    print("written", a.out)


if __name__ == "__main__":
    main()
