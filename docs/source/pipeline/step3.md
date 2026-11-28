# Step 3 — zero-DM impulses

```bash
python3 tools/rfi_impulses.py step2.fil step3.fil
python3 tools/rfi_impulses.py step2.fil step3.fil --thresholds 10 8 6 5
```

Radars and other pulsed transmitters produce short, strong events that are not dispersed. They
appear in a single-pulse search at all DMs and are the main source of false candidates. Step 3 finds
them in the zero-DM series of the full band and of 16 sub-bands and replaces them with noise, after a
dispersion veto.

## 1. Detection

- Every channel is normalised with the robust median and σ of the block (4 s); constant (masked)
  channels are excluded.
- Zero-DM series are formed for the full band and for 16 sub-bands (`--nsub`), each with unit noise and
  a running baseline subtracted.
- For every boxcar width $W = 2^k$ samples up to 32 ms (`--max-width`) and every series, the robust σ is
  estimated and stretches above the first threshold are flagged; σ is re-estimated excluding them,
  and so on for the next thresholds (`--thresholds`, default 8 and 6). This **iterative threshold**
  keeps dense trains of impulses from inflating the noise estimate.
- Detections at different widths and in different series that overlap in time form one group, with
  the set of sub-bands hit (S/N > 3 at the peak).

**Peeling.** Within a group (e.g. a radar train) every disjoint impulse is a separate event: boxcars
are taken in order of decreasing S/N, discarding those that overlap one already taken.

## 2. Dispersion veto

For every event:

- **Narrow shortcut.** A burst at DM ≥ 15 cannot look narrower at DM 0 than its own dispersion within
  the series where it is seen. Events narrower than half of that dispersion are interference, with no
  further computation.
- Otherwise the sub-band series are dedispersed (boxcar at the event width) over a grid of DMs from 0
  to 1000, looking for a dispersed track through the event. The event is **protected** if:
  - the best S/N at DM ≥ 15 exceeds the best S/N at DM < 15 by a factor ≥ 1.05 (`--protect-ratio`),
  - that S/N is ≥ 7, and
  - along the track at least 40% of the sub-bands have S/N > 2 (a real burst is extended in
    frequency; a track that collects a few strong sub-bands is other interference crossed by chance).
- For partial-band events only the sub-bands not hit are used.
- **Two-stage veto.** If a protected track does not explain the other broadband pulses of the same
  group within its sweep, the veto is repeated with those pulses blanked: a dispersed track drawn
  through a train of radar pulses is otherwise easy to find by chance.
- An event lying on the dispersed track of an event already protected in the same group is protected
  too (a burst seen at DM 0 in several sub-bands produces several events along one track).

## 3. Replacement

For the events not protected, the rectangle time × channels of the sub-bands hit (all channels if the
event is broadband or hits at least half of the sub-bands) is replaced with Gaussian noise.

- **Region growing.** The rectangle is extended while the adjacent rows still contain signal in the
  replaced sub-bands (S/N > 3.5 in the combined series or > 5 in a single sub-band). The edges of an
  impulse can be misaligned between sub-bands; an edge left outside would become a new 1–2-sample
  impulse.
- **Local level.** The replacement noise is at the level of the block, unless the flanks of the event
  (event-free rows on both sides, at least 4 ms or 2 event widths) differ significantly from it
  (> 5σ): then their mean, interpolated across the rectangle, is used. An impulse on a raised background
  therefore does not leave a "hole" with sharp edges, which dedispersed would create new candidates.
- All other samples are identical to the input.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--thresholds T [T ...]` | 8 6 | iterative S/N thresholds |
| `--max-width S` | 0.032 | maximum boxcar width [s] |
| `--nsub N` | 16 | number of sub-bands |
| `--no-veto` | off | disable the dispersion veto (not recommended) |
| `--dm-min DM` | 15 | minimum DM considered dispersed |
| `--dm-max DM` | 1000 | maximum DM of the veto grid |
| `--protect-ratio R` | 1.05 | S/N ratio dispersed / non-dispersed for protection |

## Outputs

- `OUT.impulses.json`: number of events, removed, protected (with their DM and S/N), narrow-shortcut
  events, fraction of data replaced, configuration.
- `OUT.impulses_events.csv`: one event per row (time, width, series, S/N at DM 0, sub-bands hit).

## Validated behaviour

`tests/test_impulses.py` and synthetic DM × width grids with full- and partial-band pulses, dense
irregular trains, raised baselines and misaligned edges: zero-DM events are strongly reduced, the
fraction of data replaced is small, and clean noise is unchanged. Bursts too faint to be detected at
DM 0 are never touched.

:::{important}
A burst bright enough to be detected at DM 0 is protected only if its width is at most about 0.7 times
its own dispersion sweep across the band. Wider bursts, and bursts at DM < 20, may be removed. See
{doc}`../limitations`.
:::
