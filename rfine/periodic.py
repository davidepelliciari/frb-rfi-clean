"""
Step 2: individuazione automatica e sottrazione delle componenti periodiche (RFI periodico).

Passaggio 1 - analisi (una lettura del file)
  * serie a DM 0: banda intera a risoluzione nativa e 4 quarti di banda (decimati di un fattore 4),
    tenute in memoria;
  * spettro di potenza (Welch, finestra di Hann) della banda intera fino alla frequenza di Nyquist
    nativa, quindi senza aliasing;
  * righe: massimi locali di spettro/continuo (mediana mobile su 2 Hz) oltre `line_thresh`;
  * famiglie: per ogni frequenza candidata f0 (riga/k) si sommano i pesi log10(rapporto) delle righe
    che cadono su un'armonica n*f0 (entro 2 bin), meno il contributo atteso per caso
    (peso totale x 4 df / f0); si sceglie la f0 con l'eccesso maggiore, si tolgono le sue righe e si
    ripete. Se due famiglie hanno un sottomultiplo comune (es. 50 Hz e 166.67 Hz -> 16.67 Hz) viene
    scelto quello, perche' spiega piu' righe;
  * affinamento della frequenza: si piega la serie a tratti, si misura lo spostamento del profilo
    nel tempo (correlazione circolare) e si corregge f0 (precisione ~ tsamp / (P * durata));
  * test di dispersione: si piegano i 4 quarti di banda e si misura il ritardo tra i profili; se e'
    compatibile con una sorgente dispersa con DM >= `protect_dm` la famiglia NON viene sottratta
    (possibile pulsar) e viene segnalata.

Passaggio 2 - sottrazione
  per ogni canale e tratto (almeno `min_cycles` periodi) il profilo medio clippato a risoluzione
  nativa (un intervallo di fase per campione) viene sottratto in base alla fase. Sottrarre la media
  per fase equivale a togliere la potenza alle armoniche n*f0 (tutte, fino a Nyquist) nella banda
  1/durata del tratto; un burst contribuisce al profilo per ~1/(numero di periodi) della sua
  ampiezza, e i suoi campioni brillanti sono esclusi dal clipping. Uscite intere: arrotondamento
  stocastico.

Passaggio 3 - verifica
  spettro dell'output, righe residue, grafico prima/dopo. Con iterations > 1, se restano famiglie
  sottraibili si ripete.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .parallel import block_rng, context, preallocate, run_blocks, write_at
from .sigproc import Filterbank, pack_bits, write_header
from .spectrum import continuum, find_lines

KDM = 4.148808e3
CHUNK_SAMPLES = 4096          # rows per cache-sized piece in the element-wise passes (does not change the result)
CHUNK_ELEMS = 1 << 20         # elements per cache-sized piece of the phase-folded arrays


@dataclass
class PeriodicConfig:
    freqs: list | None = None      # frequenze fondamentali manuali [Hz]; None = ricerca automatica
    fmin_fund: float = 5.0         # fondamentale minima considerata [Hz]
    line_thresh: float = 8.0       # soglia spettro/continuo per le righe
    nlines: int = 300              # righe piu' forti considerate
    max_families: int = 8
    welch_seg: float = 4.0         # durata (circa) dei segmenti dello spettro [s]
    segment: float = 10.0          # durata minima dei tratti di sottrazione [s]
    min_cycles: int = 200          # periodi minimi per tratto
    clip: float = 4.0              # clipping del profilo (deviazioni standard per intervallo di fase)
    refine: bool = True
    refine_seg_max: float = 60.0   # durata massima dei tratti per l'affinamento della frequenza [s]
    match_tol: float = 0.5         # tolleranza armonica (in bin di frequenza dello spettro)
    protect: bool = True           # test di dispersione (non sottrarre segnali dispersi)
    protect_dm: float = 2.0
    protect_min_period: float = 0.0015   # periodi piu' corti non vengono testati (non sono pulsar)
    protect_untested: bool = True  # se il test non e' conclusivo, la famiglia non viene sottratta
    min_period_samples: float = 8.0  # periodo minimo (in campioni) di una famiglia da sottrarre
    min_power_frac: float = 1e-4   # contributo minimo alla varianza della serie a DM 0
    iterations: int = 2
    dither: bool = True
    seed: int = 0
    chan_group: int = 32           # canali elaborati insieme (memoria)


# =========================================================================== analisi
class _Spectrum:
    """Spettro della serie a banda intera a DM 0 e serie dei quarti di banda, accumulati a blocchi di L campioni
    (segmenti di Welch). I dati si possono fornire a pezzi di qualunque lunghezza (feed): vengono rielaborati
    esattamente negli stessi blocchi di L campioni, quindi il risultato non dipende dalla suddivisione."""

    def __init__(self, fb, cfg, nsamp):
        self.fb, self.ts, self.nsamp = fb, fb.tsamp, nsamp
        nch = fb.nchans
        self.L = L = 1 << int(round(np.log2(max(64, cfg.welch_seg / self.ts))))
        q_edges = np.linspace(0, nch, 5).round().astype(int)
        self.Mq = np.zeros((nch, 4), np.float32)
        for j in range(4):
            self.Mq[q_edges[j]:q_edges[j + 1], j] = 1
        self.qfreq = np.array([fb.freqs[q_edges[j]:q_edges[j + 1]].mean() for j in range(4)])
        self.full = np.empty(nsamp, np.float32)
        self.quart = np.zeros((nsamp // 4, 4), np.float32)
        self.win = np.hanning(L)
        self.U = (self.win ** 2).mean()
        self.psd = np.zeros(L // 2 + 1)
        self.nps = 0
        self.pos = 0                 # campioni gia' elaborati
        self.pend = []               # pezzi in attesa di completare un blocco di L campioni
        self.npend = 0

    def _block(self, s0, raw):
        self.add(s0, *_spec_parts(raw, s0, self.Mq, self.win, self.L))

    def add(self, s0, full, quart, p):
        """Adds the parts of the block starting at s0 (blocks must be added in order)."""
        self.full[s0:s0 + full.size] = full
        if quart is not None:
            self.quart[s0 // 4:s0 // 4 + quart.shape[0]] = quart
        if p is not None:
            self.psd += p
            self.nps += 1

    def feed(self, raw):
        raw = raw[: max(0, self.nsamp - self.pos - self.npend)]
        if not raw.shape[0]:
            return
        self.pend.append(raw)
        self.npend += raw.shape[0]
        if self.npend < self.L:
            return
        buf = np.concatenate(self.pend) if len(self.pend) > 1 else self.pend[0]
        k = 0
        while buf.shape[0] - k >= self.L:
            self._block(self.pos, buf[k:k + self.L])
            self.pos += self.L
            k += self.L
        rest = buf[k:]
        self.pend = [rest] if rest.shape[0] else []
        self.npend = rest.shape[0]

    def result(self):
        if self.npend:
            buf = np.concatenate(self.pend) if len(self.pend) > 1 else self.pend[0]
            self._block(self.pos, buf)
            self.pos += buf.shape[0]
            self.pend, self.npend = [], 0
        L, ts = self.L, self.ts
        f = np.fft.rfftfreq(L, ts)
        psd = self.psd / max(self.nps, 1) * 2 * ts / (L * self.U)
        psd[0] = 0
        return dict(fb=self.fb, ts=ts, nsamp=self.nsamp, full=self.full, quart=self.quart, qfreq=self.qfreq, f=f, psd=psd)


def _spec_parts(raw, s0, Mq, win, L):
    """Full-band series, quarter-band series (summed by 4) and power spectrum of one block of L samples."""
    n = raw.shape[0]
    xf = raw.astype(np.float32)
    full = xf.sum(1)
    q = xf @ Mq
    m = (n // 4)
    quart = q[: m * 4].reshape(m, 4, 4).sum(1) if (m and s0 % 4 == 0) else None
    p = None
    if n == L:
        y = (full - full.mean()) * win
        p = np.abs(np.fft.rfft(y)) ** 2
    return full, quart, p


def _spec_worker(s0):
    cx = context()
    fb = Filterbank(cx["path"])
    raw = fb.read(s0, min(cx["L"], cx["nsamp"] - s0))
    return s0, _spec_parts(raw, s0, cx["Mq"], cx["win"], cx["L"])


def analyze(path, cfg: PeriodicConfig, verbose=True, tmax=None, nproc: int = 1):
    fb = Filterbank(path)
    nsamp = fb.nsamp if tmax is None else min(fb.nsamp, int(tmax / fb.tsamp))
    sp = _Spectrum(fb, cfg, nsamp)
    t0 = time.time()
    if nproc > 1:
        ctx = dict(path=fb.path, L=sp.L, nsamp=nsamp, Mq=sp.Mq, win=sp.win)
        for s0, parts in run_blocks(_spec_worker, range(0, nsamp, sp.L), nproc, ctx):
            sp.add(s0, *parts)
        sp.pos = nsamp
    else:
        for _, raw in fb.blocks(sp.L, 0, nsamp):
            sp.feed(raw)
    an = sp.result()
    if verbose:
        print(f"  analisi: {nsamp * fb.tsamp:.1f} s, spettro fino a {an['f'][-1]:.0f} Hz (risoluzione {an['f'][1]:.3f} Hz), "
              f"{time.time() - t0:.0f} s", flush=True)
    return an


def _fit_family(fl, w, f0, df, fnyq, tol=0.5):
    nmax = max(1, int(fnyq / f0))
    ok = np.zeros(fl.size, bool)
    for _ in range(4):
        n = np.round(fl / f0)
        ok = (n >= 1) & (n <= nmax) & (np.abs(fl - n * f0) <= tol * df)
        if not ok.any():
            return f0, ok
        f0 = float(np.sum(w[ok] * n[ok] * fl[ok]) / np.sum(w[ok] * n[ok] ** 2))
    n = np.round(fl / f0)
    ok = (n >= 1) & (n <= nmax) & (np.abs(fl - n * f0) <= tol * df)
    return f0, ok


def find_families(lines, df, fnyq, cfg: PeriodicConfig):
    if not lines:
        return []
    lines = sorted(lines, key=lambda x: -x["ratio"])[: cfg.nlines]
    fl = np.array([x["freq_hz"] for x in lines])
    w = np.log10(np.array([x["ratio"] for x in lines]))
    rem = np.ones(fl.size, bool)
    fams = []
    while rem.any() and len(fams) < cfg.max_families:
        idx = np.flatnonzero(rem)
        top = idx[np.argsort(-w[idx])][:40]
        best = None
        for i in top:
            for k in range(1, 61):
                f0 = fl[i] / k
                if f0 < cfg.fmin_fund:
                    break
                f0r, ok = _fit_family(fl[rem], w[rem], f0, df, fnyq, cfg.match_tol)
                score = w[rem][ok].sum()
                # contributo atteso per caso: ogni riga cade entro +-tol*df da un'armonica con prob. 2*tol*df/f0
                excess = score - w[rem].sum() * min(1.0, 2 * cfg.match_tol * df / f0r)
                key = (excess, f0r)
                if best is None or key[0] > best[0] + 1e-9:
                    best = (excess, f0r, ok)
        if best is None or best[0] <= 0.5:
            break
        excess, f0r, ok = best
        sel = idx[ok]
        nmatched = np.round(fl[sel] / f0r)
        fams.append(dict(f0_hz=f0r, n_lines=int(ok.sum()), n_max=int(nmatched.max()), weight=float(w[sel].sum()),
                         excess=float(excess),
                         lines_hz=sorted(float(x) for x in fl[sel])[:50]))
        rem[sel] = False
    return fams


def _fold_series(x, start, ts, f, K):
    t = (start + np.arange(x.size) + 0.5) * ts
    b = np.minimum((np.mod(t * f, 1.0) * K).astype(np.int64), K - 1)
    cnt = np.bincount(b, minlength=K)
    return np.bincount(b, x, K) / np.maximum(cnt, 1), cnt


def _fold_long(x, ts, f, K, chunk=1 << 22):
    """Piegatura di una serie lunga, a pezzi (memoria contenuta)."""
    S = np.zeros(K)
    C = np.zeros(K)
    for a in range(0, x.size, chunk):
        xs = x[a:a + chunk].astype(np.float64)
        t = (a + np.arange(xs.size) + 0.5) * ts
        b = np.minimum((np.mod(t * f, 1.0) * K).astype(np.int64), K - 1)
        S += np.bincount(b, xs, K)
        C += np.bincount(b, minlength=K)
    return S / np.maximum(C, 1), C


def _xcorr_lag(a, b):
    """Spostamento circolare (in intervalli) che allinea b ad a, con interpolazione parabolica."""
    A = np.fft.rfft(a - a.mean())
    B = np.fft.rfft(b - b.mean())
    c = np.fft.irfft(A * np.conj(B), a.size)
    i = int(np.argmax(c))
    y0, y1, y2 = c[i - 1], c[i], c[(i + 1) % a.size]
    den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    lag = (i + d) % a.size
    if lag > a.size / 2:
        lag -= a.size
    peak = y1 / (np.sqrt(np.sum((a - a.mean()) ** 2) * np.sum((b - b.mean()) ** 2)) + 1e-30)
    return lag, peak


def refine_frequency(full, ts, f0, cfg: PeriodicConfig, df=None, n_max=1):
    """
    Affina f0 misurando lo spostamento del profilo piegato nel tempo, a stadi: si parte da tratti
    brevi, adatti all'incertezza iniziale (la deriva in un tratto deve restare << 1 ciclo), e li si
    allunga di un fattore 4 a ogni stadio fino a refine_seg_max.
    """
    P = 1.0 / f0
    K = max(8, int(round(P / ts)))
    dur = full.size * ts
    sig_f = (cfg.match_tol * df / max(n_max, 1)) if df else 0.05 * f0     # incertezza iniziale
    T = max(20 * P, min(0.1 / sig_f, cfg.refine_seg_max))
    f = f0
    stages = []
    while True:
        nseg = int(round(T / ts))
        if full.size // nseg < 4:
            break
        profs, tc = [], []
        for s0 in range(0, full.size - nseg + 1, nseg):
            p, _ = _fold_series(full[s0:s0 + nseg].astype(np.float64), s0, ts, f, K)
            profs.append(p)
            tc.append((s0 + nseg / 2) * ts)
        profs = np.array(profs)
        ref = profs.sum(0)
        res = [_xcorr_lag(ref, p) for p in profs]
        lags = np.unwrap(np.array([r[0] for r in res]) / K * 2 * np.pi) / (2 * np.pi)
        tc = np.array(tc)
        b = np.polyfit(tc, lags, 1)[0]
        cands = [f, f + b, f - b]
        score = [_fold_long(full, ts, fc, K)[0].var() for fc in cands]
        f = cands[int(np.argmax(score))]
        stages.append(dict(segment_s=T, correction_hz=f - cands[0]))
        if T >= cfg.refine_seg_max or T * 4 > dur / 4:
            break
        T = min(T * 4, cfg.refine_seg_max)
    return f, dict(f_initial=f0, f_refined=f, rel_change=(f - f0) / f0, stages=stages)


def dispersion_test(quart, qfreq, ts, f0, cfg: PeriodicConfig):
    """Ritardo tra i profili dei quarti di banda; DM equivalente."""
    P = 1.0 / f0
    out = dict(tested=False)
    if P < cfg.protect_min_period:
        out["reason"] = "periodo troppo corto per una pulsar"
        return out
    ts4 = 4 * ts
    K = max(8, int(round(P / ts4)))
    profs, snr = [], []
    for j in range(4):
        x = quart[:, j]
        p, cnt = _fold_long(x, ts4, f0, K)
        sig = float(x[::16].std()) / np.sqrt(max(cnt.mean(), 1))
        profs.append(p)
        snr.append(np.sqrt(max(p.var(), 0)) / sig if sig > 0 else 0.0)
    jref = int(np.argmax(qfreq))
    good = [j for j in range(4) if j != jref and snr[j] >= 5 and snr[jref] >= 5]
    if not good:
        out["reason"] = "profili dei quarti di banda troppo deboli per il test"
        out["snr_quarters"] = [float(s) for s in snr]
        return out
    dms = []
    for j in good:
        lag, peak = _xcorr_lag(profs[j], profs[jref])     # >0: il quarto j arriva dopo il riferimento
        dt = lag * ts4
        k = KDM * (qfreq[j] ** -2 - qfreq[jref] ** -2)
        dms.append(dt / k)
    dm = float(np.median(dms))
    out.update(tested=True, dm_equiv=dm, dm_quarters=[float(x) for x in dms],
               snr_quarters=[float(s) for s in snr], dispersed=bool(abs(dm) >= cfg.protect_dm and dm > 0))
    return out


# =========================================================================== sottrazione
def _phase_groups(s0, n, ts, f):
    """Intervalli di fase (uno per campione del periodo) e ordinamento dei campioni per fase."""
    K = max(2, int(round(1.0 / (f * ts))))
    t = (s0 + np.arange(n) + 0.5) * ts
    b = np.minimum((np.mod(t * f, 1.0) * K).astype(np.int64), K - 1)
    order = np.argsort(b, kind="stable")
    cnt = np.bincount(b, minlength=K)
    nz = np.flatnonzero(cnt)
    starts = np.concatenate([[0], np.cumsum(cnt)])[nz]
    return b, order, b[order], nz, starts, cnt[nz], K


def _subtract_segment(raw, s0, ts, fams, cfg, rng, lo, hi, dtype, nbits):
    """
    Sottrazione del profilo medio clippato per ogni famiglia, vettorizzata su gruppi di canali:
    i campioni vengono ordinati per fase una volta per tratto, e somme, clipping e profilo sono
    calcolati con np.add.reduceat sugli intervalli di fase.
    """
    n, nch = raw.shape
    out = np.empty((n, nch), dtype if nbits >= 8 else np.uint8)
    removed_var = []
    groups = []
    for fam in fams:
        f = fam["f_use"]
        K = max(2, int(round(1.0 / (f * ts))))
        if abs(1.0 - f * K * ts) * n < 0.3:
            # periodo = K campioni esatti (entro 0.3 campioni sul tratto): raggruppamento con reshape
            ph0 = int(np.floor(np.mod((s0 + 0.5) * ts * f, 1.0) * K)) % K
            ncyc = int(np.ceil((ph0 + n) / K))
            valid = np.zeros(ncyc * K, bool)
            valid[ph0:ph0 + n] = True
            groups.append(("exact", K, ph0, ncyc, valid.reshape(ncyc, K)))
        else:
            groups.append(("general",) + _phase_groups(s0, n, ts, f))
    for g0 in range(0, nch, cfg.chan_group):
        g1 = min(nch, g0 + cfg.chan_group)
        rawg = raw[:, g0:g1]
        x = None                     # float32 copy, made only if needed (the 'exact' branch converts while folding)
        v0 = rawg[::8].astype(np.float32).var(0)
        const = rawg.min(0) == rawg.max(0)                     # canali costanti (es. mascherati): non si toccano
        for grp in groups:
            if grp[0] == "exact":
                _, K, ph0, ncyc, V = grp
                buf = np.zeros((ncyc * K, g1 - g0), np.float32)
                buf[ph0:ph0 + n] = rawg if x is None else x
                A = buf.reshape(ncyc, K, g1 - g0)
                c = np.maximum(V.sum(0), 1)[:, None].astype(np.float32)
                # clipped mean profile, in cache-sized groups of phase bins: the sums over the cycles of each
                # bin are done in the same order, so the result is identical to doing all bins at once
                T = np.empty((K, g1 - g0), np.float64)     # float32 / integer count -> float64, as before
                kc = max(1, CHUNK_ELEMS // max(1, ncyc * (g1 - g0)))
                for k0 in range(0, K, kc):
                    k1 = min(K, k0 + kc)
                    Ak = A[:, k0:k1]
                    ck = c[k0:k1]
                    m = Ak.sum(0) / ck
                    sd = np.sqrt(np.maximum((Ak * Ak).sum(0) / ck - m * m, 0))
                    sd[sd <= 0] = np.inf
                    ok = (np.abs(Ak - m[None]) <= cfg.clip * sd[None]) & V[:, k0:k1, None]
                    T[k0:k1] = (Ak * ok).sum(0) / np.maximum(ok.sum(0), 1)
                T -= T.mean(0, keepdims=True)
                T[:, const] = 0
                A -= T[None]
                x = buf[ph0:ph0 + n]         # view: buf is not used again
                continue
            _, b, order, bs, nz, starts, cnt, K = grp
            if x is None:
                x = rawg.astype(np.float32)
            xs = x[order]                                         # campioni ordinati per fase
            c = cnt[:, None].astype(np.float64)
            S1 = np.add.reduceat(xs, starts, axis=0, dtype=np.float64)
            S2 = np.add.reduceat(xs * xs, starts, axis=0, dtype=np.float64)
            m = S1 / c
            sd = np.sqrt(np.maximum(S2 / c - m * m, 0))
            sd[sd <= 0] = np.inf
            pos = np.searchsorted(nz, bs)                         # indice dell'intervallo per ogni campione ordinato
            ok = np.abs(xs - m[pos].astype(np.float32)) <= (cfg.clip * sd[pos]).astype(np.float32)
            Sc = np.add.reduceat(np.where(ok, xs, 0), starts, axis=0, dtype=np.float64)
            Nc = np.add.reduceat(ok, starts, axis=0, dtype=np.float64)
            T = np.where(Nc > 0, Sc / np.maximum(Nc, 1), m)
            T -= T.mean(0, keepdims=True)
            T[:, const] = 0
            Tfull = np.zeros((K, g1 - g0), np.float32)
            Tfull[nz] = T
            x -= Tfull[b]
        v1 = x[::8].var(0)
        live = v0 > 0
        if live.any():
            removed_var.extend((1 - v1[live] / v0[live]).tolist())
        if nbits == 32:
            out[:, g0:g1] = x
        else:
            for a0 in range(0, n, CHUNK_SAMPLES):       # same random numbers in the same order, cache-sized
                a1 = min(n, a0 + CHUNK_SAMPLES)
                xa = x[a0:a1]
                y = np.floor(xa + rng.random(xa.shape, dtype=np.float32)) if cfg.dither else np.rint(xa)
                y[:, const] = raw[a0:a1, g0:g1][:, const]
                out[a0:a1, g0:g1] = np.clip(y, lo, hi)
    return out, (float(np.median(removed_var)) if removed_var else 0.0)


def _seg_worker(s0):
    """Subtraction on the segment starting at s0; writes it into the output file (worker function)."""
    cx = context()
    fb = Filterbank(cx["path"])
    n = min(cx["nseg"], cx["nsamp"] - s0)
    raw = fb.read(s0, n)
    rng = block_rng(cx["cfg"].seed, 2, s0 // cx["nseg"])
    y, vr = _subtract_segment(raw, s0, fb.tsamp, cx["fams"], cx["cfg"], rng, cx["lo"], cx["hi"], fb.dtype, fb.nbits)
    off = cx["hdr_len"] + s0 * fb.bytes_per_samp
    if fb.nbits < 8:
        write_at(cx["out"], off, pack_bits(y.astype(np.uint8).ravel(), fb.nbits).tobytes())
    else:
        write_at(cx["out"], off, y.tobytes())
    return s0, vr, (y if cx["return_y"] else None)


def subtract(path, out, fams, cfg: PeriodicConfig, verbose=True, tmax=None, spectrum=False, nproc: int = 1):
    """Con spectrum=True restituisce anche l'analisi (come analyze) dell'output: calcolata mentre lo si scrive
    con un solo processo, rileggendo l'output in parallelo con piu' processi (stesso risultato)."""
    fb = Filterbank(path)
    ts = fb.tsamp
    nsamp = fb.nsamp if tmax is None else min(fb.nsamp, int(tmax / ts))
    if fb.nbits == 32:
        lo, hi = -np.inf, np.inf
    else:
        lo, hi = (-128, 127) if fb.dtype == np.int8 else (0, 2 ** fb.nbits - 1)
    Pmax = max(1.0 / f["f_use"] for f in fams)
    nseg = int(round(max(cfg.segment, cfg.min_cycles * Pmax) / ts))
    items = [(k, (nsamp if k == "nsamples" else v)) for k, v in fb.items]
    seg_info = []
    t0 = time.time()
    stream = spectrum and nproc <= 1
    sp = _Spectrum(fb, cfg, nsamp) if stream else None
    header = write_header(items)
    preallocate(out, header, nsamp * fb.bytes_per_samp)
    ctx = dict(path=fb.path, nseg=nseg, nsamp=nsamp, fams=fams, cfg=cfg, lo=lo, hi=hi, hdr_len=len(header),
               out=str(out), return_y=stream)
    for s0, vr, y in run_blocks(_seg_worker, range(0, nsamp, nseg), nproc, ctx):
        if sp is not None:
            sp.feed(y)
        seg_info.append(dict(t0=float(s0 * ts), frac_var_removed_median=vr))
        if verbose:
            print(f"  sottrazione: t={s0 * ts:8.1f} s, varianza per canale rimossa {vr * 100:.3f}%  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if spectrum:
        an = sp.result() if sp is not None else analyze(out, cfg, False, tmax, nproc)
        an["fb"] = Filterbank(out)
        return seg_info, an
    return seg_info


# =========================================================================== driver
def _families_for(an, cfg, verbose, manual=None):
    f, psd = an["f"], an["psd"]
    df = f[1] - f[0]
    lines = find_lines(f, psd, thresh=cfg.line_thresh, fmin=cfg.fmin_fund, nmax=cfg.nlines)
    if manual:
        fams = [dict(f0_hz=float(x), n_lines=None, manual=True) for x in manual]
    else:
        fams = find_families(lines, df, f[-1], cfg)
    tot_var = float(np.sum(psd[1:]) * df)
    cont = continuum(psd, df)
    for fam in fams:
        fu = fam["f0_hz"]
        # contributo della famiglia alla varianza della serie a DM 0 (potenza delle righe sopra il continuo)
        nh = np.arange(1, int(f[-1] / fu) + 1)
        ib = np.clip(np.round(nh * fu / df).astype(int), 1, psd.size - 2)
        exc = sum(float(np.maximum(psd[i - 1:i + 2] - cont[i - 1:i + 2], 0).sum()) for i in ib) * df
        fam["power_frac"] = exc / tot_var if tot_var > 0 else 0.0
        fam["period_samples"] = 1.0 / (fu * an["ts"])
        skip = None
        if fam["period_samples"] < cfg.min_period_samples:
            skip = f"periodo di {fam['period_samples']:.1f} campioni (< {cfg.min_period_samples})"
        elif fam["power_frac"] < cfg.min_power_frac:
            skip = f"contributo trascurabile ({fam['power_frac']:.1e} della varianza)"
        if skip and not fam.get("manual"):
            fam.update(f_use=fu, protected=True, skipped=skip)
            if verbose:
                print(f"  famiglia f0 = {fu:.6f} Hz: ignorata, {skip}", flush=True)
            continue
        if cfg.refine:
            fu, rinfo = refine_frequency(an["full"], an["ts"], fu, cfg, df=an["f"][1] - an["f"][0],
                                         n_max=fam.get("n_max") or 1)
            fam["refine"] = rinfo
        fam["f_use"] = fu
        fam["period_ms"] = 1e3 / fu
        if cfg.protect:
            dt_ = dispersion_test(an["quart"], an["qfreq"], an["ts"], fu, cfg)
            fam["dispersion"] = dt_
            fam["protected"] = bool(dt_.get("dispersed", False)) or (
                cfg.protect_untested and not dt_.get("tested", False) and "troppo corto" not in dt_.get("reason", ""))
        else:
            fam["protected"] = False
        if verbose:
            if not fam["protected"]:
                st = f"da sottrarre (circa {fam['power_frac'] * 100:.2f}% della varianza a DM 0)"
            elif fam.get("dispersion", {}).get("tested"):
                st = "PROTETTA (segnale disperso, possibile pulsar)"
            else:
                st = "NON sottratta (test di dispersione non conclusivo)"
            nl = fam.get("n_lines")
            print(f"  famiglia f0 = {fu:.6f} Hz (P = {1e3 / fu:.4f} ms)"
                  + (f", {nl} righe" if nl is not None else ", manuale")
                  + (f", DM equivalente {fam['dispersion'].get('dm_equiv', float('nan')):.1f}"
                     if cfg.protect and fam["dispersion"].get("tested") else "")
                  + f": {st}", flush=True)
    return lines, fams


def _plot_compare(path_png, f, psd_a, psd_b, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = f[1] - f[0]
    ca, cb = continuum(psd_a, df), continuum(psd_b, df)
    sel = f > 0
    fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    ax[0].loglog(f[sel], psd_a[sel], lw=0.4, label="prima")
    ax[0].loglog(f[sel], psd_b[sel], lw=0.4, label="dopo", alpha=0.8)
    ax[0].set_ylabel("densita' spettrale")
    ax[0].legend(fontsize=8)
    ax[0].set_title(title, fontsize=10)
    ax[1].loglog(f[sel], (psd_a / ca)[sel], lw=0.4, label="prima")
    ax[1].loglog(f[sel], (psd_b / cb)[sel], lw=0.4, label="dopo", alpha=0.8)
    ax[1].axhline(8, color="r", ls=":", lw=0.8)
    ax[1].set_ylabel("spettro / continuo")
    ax[1].legend(fontsize=8)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(psd_a > 0, psd_b / np.where(psd_a > 0, psd_a, 1), np.nan)
    ax[2].loglog(f[sel], r[sel], lw=0.3, color="k")
    ax[2].axhline(1, color="r", lw=0.8)
    ax[2].set_ylabel("dopo / prima")
    ax[2].set_xlabel("frequenza [Hz]")
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)
    plt.close(fig)


def _top_lines(lines, n=30):
    return [dict(freq_hz=x["freq_hz"], ratio=x["ratio"]) for x in sorted(lines, key=lambda x: -x["ratio"])[:n]]


def run_periodic(path, out, cfg: PeriodicConfig | None = None, verbose=True, report=None, tmax=None,
                 nproc: int = 1) -> dict:
    cfg = cfg or PeriodicConfig()
    t_start = time.time()
    out = Path(out)
    if verbose:
        fb = Filterbank(path)
        print(f"{fb.path}: {fb.nchans} canali, tsamp {fb.tsamp * 1e6:.3g} us, {fb.duration:.1f} s, {fb.nbits} bit")
        print("Analisi dello spettro e delle famiglie di righe")
    an0 = analyze(path, cfg, verbose, tmax, nproc)
    lines0, fams = _families_for(an0, cfg, verbose, manual=cfg.freqs)
    an0 = dict(f=an0["f"], psd=an0["psd"])          # libera le serie temporali (memoria)
    history = []
    an_out = None
    src = Path(path)
    it = 0
    all_fams = []
    while True:
        todo = [f for f in fams if not f["protected"]]
        all_fams.extend(fams)
        if not todo:
            if src != Path(path):
                break
            # niente da sottrarre: copia identica
            if verbose:
                print("Nessuna famiglia da sottrarre: l'output e' una copia dell'input")
            fb = Filterbank(path)
            nsamp = fb.nsamp if tmax is None else min(fb.nsamp, int(tmax / fb.tsamp))
            items = [(k, (nsamp if k == "nsamples" else v)) for k, v in fb.items]
            with open(out, "wb") as fo:
                fo.write(write_header(items))
                for _, raw in fb.blocks(1 << 20, 0, nsamp):
                    fo.write(raw.tobytes() if fb.nbits >= 8 else pack_bits(raw.ravel(), fb.nbits).tobytes())
            src = out
            break
        it += 1
        if verbose:
            print(f"Sottrazione (iterazione {it}): {len(todo)} famiglie")
        tmp = out if src == Path(path) else out.with_name(out.name + ".tmp")
        seg, an = subtract(src, tmp, todo, cfg, verbose, tmax, spectrum=True, nproc=nproc)
        an_out = dict(f=an["f"], psd=an["psd"])       # spectrum of the new output, computed while writing it
        if tmp != out:
            os.replace(tmp, out)
            an["fb"] = Filterbank(out)
        src = out
        history.append(dict(iteration=it, families=[f["f_use"] for f in todo], segments=seg))
        if it >= cfg.iterations or cfg.freqs:
            break
        _, fams = _families_for(an, cfg, verbose)
        del an
    if verbose:
        print("Verifica: spettro dell'output")
    if not history:
        an1 = an0
    elif an_out is not None:
        an1 = an_out                                  # the output has not changed since it was last analysed
    else:
        an1 = analyze(out, cfg, False, tmax, nproc)
    lines1 = find_lines(an1["f"], an1["psd"], thresh=cfg.line_thresh, fmin=cfg.fmin_fund, nmax=cfg.nlines)
    rpath = Path(report) if report else Path(str(out) + ".periodic.json")
    base = str(rpath)[:-5] if str(rpath).endswith(".json") else str(rpath)
    np.savez_compressed(base + "_spectrum.npz", freq_hz=an0["f"], psd_before=an0["psd"].astype(np.float32),
                        psd_after=an1["psd"].astype(np.float32))
    try:
        _plot_compare(base + "_spectrum.png", an0["f"], an0["psd"], an1["psd"],
                      f"{Path(path).name}: serie a DM 0 prima e dopo lo step 2")
    except ImportError:
        pass
    summary = dict(input=str(path), output=str(out), config=asdict(cfg), nproc=int(nproc),
                   n_lines_before=len(lines0), n_lines_after=len(lines1),
                   lines_before=_top_lines(lines0), lines_after=_top_lines(lines1),
                   families=[{k: v for k, v in f.items()} for f in all_fams],
                   iterations=history, runtime_s=time.time() - t_start)
    rpath.write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if verbose:
        print(f"Fatto in {summary['runtime_s']:.0f} s. Righe oltre {cfg.line_thresh}x il continuo: "
              f"{len(lines0)} prima, {len(lines1)} dopo.")
        if lines1:
            print("  righe residue piu' forti:", ", ".join(f"{x['freq_hz']:.2f} Hz ({x['ratio']:.0f}x)"
                                                         for x in _top_lines(lines1, 8)))
        print(f"Riassunto: {rpath}; grafico: {base}_spectrum.png")
    return summary
