"""
Step 4: sottrazione del rumore di modo comune (segnale comune a tutti i canali).

Modello, per ogni canale attivo c, sui dati normalizzati z_c = (x_c - mu_c(t)) / sigma_c:
    z_c(t) = g_c m(t) + n_c(t)
con m(t) la media di z su tutti i canali attivi (il modo comune) e g_c l'accoppiamento del canale.
L'output e' x_c - sigma_c g_c m(t). Il livello mu_c(t) e' la MEDIA del canale nel blocco (`block`
secondi), interpolata linearmente tra i centri dei blocchi vicini: con la media il modo comune ha media
nulla, quindi la sottrazione non introduce offset (con la mediana, per dati interi o con RFI positivo,
media e mediana differiscono e la differenza verrebbe sottratta come uno scalino diverso per blocco e
canale); con l'interpolazione il livello e' continuo, quindi non ci sono scalini tra i blocchi. Le
variazioni del modo comune piu' lente di qualche blocco restano nel livello mu_c(t) e quindi nei dati
(Heimdall sottrae la linea di base); quelle piu' rapide vengono sottratte.

  * mode="regress" (default): g_c stimato per regressione di z_c su m nel blocco, a risoluzione
    `fit_res` (dove il modo comune domina sul rumore bianco), con m calcolato escludendo il canale
    stesso, per non avere un bias verso 1 quando il modo comune e' debole;
  * mode="zerodm": g_c = 1 per tutti i canali (filtro a DM zero di Eatough et al. 2009).

Va applicato dopo gli step 1-3: richiede canali normalizzati e mascherati (step 1), e azzera la serie a
banda intera a DM 0 su cui lavorano gli step 2 e 3. Un FRB perde circa la frazione larghezza / sweep del
proprio segnale (in ogni istante occupa solo quella frazione dei canali, che entra nella media); per i
burst stretti ad alto DM la perdita e' trascurabile, per quelli larghi a basso DM no: va misurata con le
iniezioni.

I canali costanti (mascherati) restano identici. Con dati interi l'arrotondamento e' stocastico
(dithering), come nello step 2.

Diagnostica (OUT.commonmode.json, OUT.commonmode.npz): per blocco, il rumore della serie a banda intera
a DM 0 (media su `fit_res`) diviso quello atteso per canali indipendenti, prima e dopo (dopo e' ~0 per
costruzione); lo stesso per la differenza tra meta' alta e meta' bassa della banda, che la sottrazione non
azzera e misura la correlazione residua (1 = nessuna); i guadagni g_c.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._fast import med_mad
from .parallel import block_rng, context, preallocate, run_blocks, write_at
from .sigproc import Filterbank, pack_bits, write_header

MAD2SIG = 1.4826
CHUNK_SAMPLES = 4096          # samples per chunk inside a block (cache-sized; does not change the result)


@dataclass
class CommonModeConfig:
    block: float = 4.0            # durata dei blocchi [s]
    mode: str = "regress"         # "regress" o "zerodm"
    fit_res: float = 1e-3         # risoluzione per la stima dei guadagni e per la diagnostica [s]
    gain_min: float = -1.0
    gain_max: float = 3.0
    dither: bool = True
    seed: int = 0


def _robust(x, step):
    xs = x[::step]
    med = np.median(xs, 0)
    sig = MAD2SIG * np.median(np.abs(xs - med), 0)
    return med, sig


def _excess(m, N, r):
    """Rumore di m (media su N canali a rumore unitario) mediato su r campioni / atteso per canali indipendenti."""
    k = m.size // r
    if k < 16:
        return np.nan
    mm = m[: k * r].reshape(k, r).mean(1)
    mm = mm - np.median(mm)
    s = MAD2SIG * np.median(np.abs(mm))
    return float(s / (1.0 / np.sqrt(N * r)))


def _split_excess(d, h, N, r):
    """Come _excess, per d = media della meta' alta dei canali (h) - media della meta' bassa (N - h):
    misura la parte correlata che un solo modo comune non descrive (1 = nessuna)."""
    if h < 1 or N - h < 1:
        return np.nan
    # varianza attesa della differenza per canali indipendenti a rumore unitario: 1/h + 1/(N-h)
    k = d.size // r
    if k < 16:
        return np.nan
    dd = d[: k * r].reshape(k, r).mean(1)
    dd = dd - np.median(dd)
    s = MAD2SIG * np.median(np.abs(dd))
    return float(s / np.sqrt((1.0 / h + 1.0 / (N - h)) / r))


def _block_stats(c0):
    """Mean and robust sigma per channel of the block starting at c0 (worker function)."""
    cx = context()
    fb = Filterbank(cx["path"])
    n = min(cx["nper"], cx["nsamp"] - c0)
    raw = fb.read(c0, n)
    if raw.dtype == np.uint8:
        # exact: integer sums are exact in float64 in any order -> same value as raw.mean(0, dtype=float64)
        mu = raw.sum(0, dtype=np.int64) / n
        sub = raw[::max(1, n // 8192)]
        _, mad = med_mad(sub.astype(np.float32), sub)
        sig = MAD2SIG * mad
    else:
        mu = raw.mean(0, dtype=np.float64)
        _, sig = _robust(raw[::max(1, n // 8192)].astype(np.float32), 1)
    return dict(c0=c0, n=n, mu=mu, sig=sig, tc=c0 + n / 2.0)


def _block(ib):
    """Common-mode subtraction for block ib; writes the output block into the output file (worker function).
    Returns the diagnostics of the block (None if the block is copied unchanged)."""
    cx = context()
    cfg, live, r, lo, hi, is_int = cx["cfg"], cx["live"], cx["r"], cx["lo"], cx["hi"], cx["is_int"]
    st = cx["stats"]
    fb = Filterbank(cx["path"])
    cur = st[ib]
    prev = st[ib - 1] if ib > 0 else None
    nxt = st[ib + 1] if ib + 1 < len(st) else None
    c0, n, sig = cur["c0"], cur["n"], cur["sig"]
    raw = fb.read(c0, n)
    off = cx["hdr_len"] + c0 * fb.bytes_per_samp

    def write(res):
        if fb.nbits < 8:
            write_at(cx["out"], off_w[0], pack_bits(res.astype(np.uint8).ravel(), fb.nbits).tobytes())
        else:
            write_at(cx["out"], off_w[0], res.tobytes())
        off_w[0] += res.shape[0] * fb.bytes_per_samp

    off_w = [off]
    ok = live & (sig > 0)
    Nb = int(ok.sum())
    if Nb < 2 or n < 4 * r:
        write(raw)
        return None
    rng = block_rng(cfg.seed, 4, ib)
    # each block is processed in chunks of `chunk` samples (a multiple of r), small enough to stay in the
    # CPU cache: the result is identical to processing the whole block at once (row-wise operations, and
    # the random numbers of the dithering are drawn in the same order), but much faster
    chunk = r * max(1, CHUNK_SAMPLES // r)
    allok = bool(ok.all())
    mc = cur["mu"][ok]
    s_ = sig[ok].astype(np.float32)
    h = Nb // 2
    k = n // r
    m = np.empty(n, np.float32)
    zlo = np.empty(n, np.float32)
    zhi = np.empty(n, np.float32)
    Z1 = np.empty((k, Nb), np.float32) if cfg.mode != "zerodm" else None
    # pass 1: normalised data z (chunk by chunk) -> common mode m, its mean on fit_res, half-band means.
    # Level of each channel: block mean, linearly interpolated between the centres of the neighbouring
    # blocks (continuous from one block to the next). With the mean, and not the median, the common
    # mode has zero mean and the subtraction introduces no offset; with the interpolation, no steps.
    for a0 in range(0, n, chunk):
        a1 = min(n, a0 + chunk)
        x = (raw[a0:a1] if allok else raw[a0:a1, ok]).astype(np.float32)
        tt = c0 + np.arange(a0, a1) + 0.5
        mu = np.empty((a1 - a0, Nb), np.float32)
        left, right = tt < cur["tc"], tt >= cur["tc"]
        for side, nb in ((left, prev), (right, nxt)):
            if not side.any():
                continue
            if nb is None:
                mu[side] = mc
            else:
                f = ((tt[side] - cur["tc"]) / (nb["tc"] - cur["tc"])).astype(np.float32)[:, None]
                mu[side] = mc + (nb["mu"][ok] - mc) * f
        # (not in place: numpy's in-place division can round differently from the out-of-place one)
        x = (x - mu) / s_
        m[a0:a1] = x.mean(1)
        zlo[a0:a1] = x[:, :h].mean(1)
        zhi[a0:a1] = x[:, h:].mean(1)
        if Z1 is not None and a0 < k * r:
            b1 = min(a1, k * r)
            Z1[a0 // r:b1 // r] = x[: b1 - a0].reshape(-1, r, Nb).mean(1)
    if cfg.mode == "zerodm":
        g = np.ones(Nb, np.float32)
    else:
        M1 = Z1.mean(1)
        Z1 = Z1 - Z1.mean(0)
        M1 = M1 - M1.mean()
        # modo comune senza il canale stesso: (N M1 - Z1_c) / (N - 1)
        Mloo = (Nb * M1[:, None] - Z1) / (Nb - 1)
        g = (Z1 * Mloo).sum(0) / np.maximum((Mloo * Mloo).sum(0), 1e-12)
        g = np.clip(g, cfg.gain_min, cfg.gain_max).astype(np.float32)
    # diagnostics; after the subtraction, the means over channels are those of z minus m x mean(g)
    gall, glo, ghi = g.mean(), g[:h].mean(), g[h:].mean()
    gfull = np.full(fb.nchans, np.nan, np.float32)
    gfull[ok] = g
    diag = dict(t=c0 * fb.tsamp, gains=gfull, ex_before=_excess(m, Nb, r), ex_after=_excess(m - m * gall, Nb, r),
                sp_before=_split_excess(zlo - zhi, h, Nb, r),
                sp_after=_split_excess((zlo - m * glo) - (zhi - m * ghi), h, Nb, r))
    # pass 2: output = x - sigma_c g_c m(t)
    sg = (s_ * g)[None, :]
    for a0 in range(0, n, chunk):
        a1 = min(n, a0 + chunk)
        x = (raw[a0:a1] if allok else raw[a0:a1, ok]).astype(np.float32)
        outv = x - sg * m[a0:a1, None]
        if is_int:
            outv = np.floor(outv + rng.random(outv.shape, dtype=np.float32)) if cfg.dither else np.rint(outv)
            outv = np.clip(outv, lo, hi)
        if allok:
            write(outv.astype(raw.dtype))
        else:
            res = raw[a0:a1].copy()
            res[:, ok] = outv.astype(raw.dtype)
            write(res)
    return diag


def run_commonmode(path, out, cfg: CommonModeConfig | None = None, verbose=True, report=None, tmax=None,
                   nproc: int = 1) -> dict:
    cfg = cfg or CommonModeConfig()
    if cfg.mode not in ("regress", "zerodm"):
        raise ValueError(f"mode sconosciuto: {cfg.mode}")
    t_start = time.time()
    fb = Filterbank(path)
    ts, nch = fb.tsamp, fb.nchans
    nsamp = fb.nsamp if tmax is None else min(fb.nsamp, int(tmax / ts))
    is_int = fb.nbits != 32
    lo, hi = ((-128, 127) if fb.dtype == np.int8 else (0, 2 ** fb.nbits - 1)) if is_int else (-np.inf, np.inf)
    nper = max(1024, int(round(cfg.block / ts)))
    r = max(1, int(round(cfg.fit_res / ts)))
    probe = fb.read(0, min(nsamp, nper)).astype(np.float32)
    sd = probe.std(0)
    live = sd > 0.05 * np.median(sd[sd > 0]) if np.any(sd > 0) else sd > 0
    N = int(live.sum())
    if N < 2:
        raise ValueError("servono almeno due canali attivi")
    if verbose:
        print(f"{fb.path}: {nch} canali ({N} attivi), tsamp {ts * 1e6:.3g} us, {nsamp * ts:.1f} s; modo comune: {cfg.mode}"
              + (f"; {nproc} processi" if nproc > 1 else ""))
    items = [(k, (nsamp if k == "nsamples" else v)) for k, v in fb.items]
    header = write_header(items)
    gains, ex_before, ex_after, sp_before, sp_after, tblk = [], [], [], [], [], []
    last = 0.0
    starts = list(range(0, nsamp, nper))
    ctx = dict(path=fb.path, nper=nper, nsamp=nsamp)
    stats = list(run_blocks(_block_stats, starts, nproc, ctx))
    preallocate(out, header, nsamp * fb.bytes_per_samp)
    ctx.update(cfg=cfg, live=live, r=r, lo=lo, hi=hi, is_int=is_int, stats=stats, hdr_len=len(header), out=str(out))
    for ib, d in enumerate(run_blocks(_block, range(len(starts)), nproc, ctx)):
        if d is None:
            continue
        gains.append(d["gains"])
        tblk.append(d["t"])
        ex_before.append(d["ex_before"])
        ex_after.append(d["ex_after"])
        sp_before.append(d["sp_before"])
        sp_after.append(d["sp_after"])
        c1 = stats[ib]["c0"] + stats[ib]["n"]
        if verbose and (time.time() - last > 30 or c1 >= nsamp):
            last = time.time()
            print(f"  t={c1 * ts:8.1f} s ({c1 / nsamp * 100:5.1f}%): eccesso di rumore a DM 0 "
                  f"(scala {cfg.fit_res * 1e3:g} ms) {ex_before[-1]:.2f} -> {ex_after[-1]:.2f}  "
                  f"({time.time() - t_start:.0f} s)", flush=True)
    G = np.array(gains) if gains else np.zeros((0, nch))
    eb, ea = np.array(ex_before), np.array(ex_after)
    sb, sa = np.array(sp_before), np.array(sp_after)
    summary = dict(input=str(path), output=str(out), duration_s=nsamp * ts, config=asdict(cfg), nproc=int(nproc),
                   n_live_channels=N, n_blocks=len(gains),
                   zerodm_excess_before_median=float(np.nanmedian(eb)) if eb.size else None,
                   zerodm_excess_after_median=float(np.nanmedian(ea)) if ea.size else None,
                   split_excess_before_median=float(np.nanmedian(sb)) if sb.size else None,
                   split_excess_after_median=float(np.nanmedian(sa)) if sa.size else None,
                   gain_median=float(np.nanmedian(G)) if G.size else None,
                   gain_p10_p90=[float(np.nanpercentile(G, 10)), float(np.nanpercentile(G, 90))] if G.size else None,
                   runtime_s=time.time() - t_start,
                   note="zerodm_excess: rumore della serie a banda intera a DM 0 (media su fit_res) / atteso per "
                        "canali indipendenti (1 = nessuna correlazione; dopo la sottrazione e' ~0 per costruzione). "
                        "split_excess: lo stesso per la differenza meta' alta - meta' bassa della banda, che la "
                        "sottrazione non azzera: misura la correlazione residua non descritta da un solo modo comune")
    rpath = Path(report) if report else Path(str(out) + ".commonmode.json")
    rpath.write_text(json.dumps(summary, indent=2))
    base = str(rpath)[:-5] if str(rpath).endswith(".json") else str(rpath)
    np.savez_compressed(base + ".npz", t_block=np.array(tblk), gains=G.astype(np.float32),
                        excess_before=eb.astype(np.float32), excess_after=ea.astype(np.float32),
                        split_before=sb.astype(np.float32), split_after=sa.astype(np.float32), freqs=fb.freqs)
    if verbose:
        print(f"Fatto in {summary['runtime_s']:.0f} s. Eccesso di rumore a DM 0 (mediana sui blocchi): "
              f"{summary['zerodm_excess_before_median']:.2f} -> {summary['zerodm_excess_after_median']:.2f}; "
              f"differenza alta-bassa {summary['split_excess_before_median']:.2f} -> "
              f"{summary['split_excess_after_median']:.2f}; "
              f"guadagni mediana {summary['gain_median']:.2f} (p10-p90 {summary['gain_p10_p90'][0]:.2f}-"
              f"{summary['gain_p10_p90'][1]:.2f})")
        print(f"Riassunto: {rpath}")
    return summary
