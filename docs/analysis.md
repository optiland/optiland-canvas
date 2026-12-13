# Analyses

An analysis is a question the tracer answers from many rays: what each
detector received, with how much noise; later, which channel a source's light
reached, how even a field is, where the light went. The answers come from the
crate `oc-analysis`, on top of the one transport engine `oc-trace`; nothing
in it traces a ray any other way. What belongs there, and what does not, is
[ADR 0003](architecture/adr/0003-analysis-crate.md).

Every analysis runs as one job, stepped a batch of launch rays at a time, so
a page can show progress and stop it. However it is stepped, the result is
the same to the bit.

## Running a job

```text
analysisBegin(requestJSON)  -> launch rays in all
analysisStep(rays)          -> fraction traced; 1 once the result is ready
analysisProgressJSON()      -> where the job is
analysisResultJSON()        -> the result, or null
analysisCancel()            -> drop the job
```

A job belongs to the scene it was begun on: its revision, its fidelity
profile and the ghost setting. The first call after any of those changes
drops the job, and `analysisProgressJSON` says why (`sceneChanged`, or
`cancelled` after `analysisCancel`). A dropped job's result is never served.
This is the reference trace's rule (`referenceBegin` / `referenceStep`).

`analysisBegin` throws, with the reason, for a request this build cannot run
or this scene cannot answer: an unknown kind, an unknown field, a detector
or a source the scene does not have, a pass count that does not divide the
kernel's 64 blocks.

## The request

```json
{"kind": "detectorStats", "rays": 20000, "passes": 16, "params": {"detectors": [6]}}
```

| Field | Meaning |
|---|---|
| `kind` | Which analysis. |
| `rays` | Launch rays in all (optional; the scene's own count if absent). At most 524,288 per pass. |
| `passes` | Independent passes the rays are split into, 2 to 64 and dividing 64 (optional; 16). The noise comes from how the passes differ. |
| `params` | What that kind needs. |

## The result

Every result carries, beside its own numbers:

- `revision` and `fidelity`: the scene and the profile it was traced with,
  and the profile's approximations;
- `approximations` and `rejected`: what the capability report says this
  scene's features were traced with, or could not be;
- `sampling`: the rays and passes traced, rays per pass, and how the noise
  was estimated. A job that stops on a noise target states where it stopped.

A number with noise is `{"value": ..., "stderr": ...}`. `stderr` is the
standard error from the passes (batch means, `s / √m`): 0 for a number with
no noise, `null` when fewer than two passes saw anything. Hit counts carry
none.

Each pass shifts the sources' sample points afresh, so the passes are
independent estimates; pass 0 is the unshifted set. The pooled values are
the kernel's own merge, so they equal the reference readout to the bit.

## detectorStats

What each detector received, per wavelength line. `params.detectors` lists
the detector ids (all detectors if absent).

Per detector: `hits`, `flux` and `signal`. Per line: `lambdaUm`,
`meanLambdaUm`, `hits`, `flux`, `centroidUv` and `rmsUv`, each axis with its
standard error. `u` and `v` are the detector's local X and Y, as in the
[detector readout](detectors.md). `bestFocusMm`, with its standard error, is
how far past the face, along its normal, the line's spot is smallest:
positive in the direction the light travels, so a beam still converging on
the face focuses past it. Each ray at `u + s·a` (its slope `a`), the spot's
variance in `s` is a parabola, least at
`-(cov(u,a) + cov(v,b)) / (var a + var b)`. It is null for a line whose rays
are all parallel, which focuses nowhere.

## What is checked

- Stepping one ray, 37, 1000 or all at once gives the same JSON.
- The pooled flux, hits and spot sizes equal the reference trace's.
- A square beam of half-width 5 mm reads an rms of 5/√3 mm and a centroid
  of 0, each within 5 standard errors; a beam that lands whole reads flux 1
  with no noise, and no best focus.
- A point 50 mm before the face reads a best focus of −50 mm, with no noise.
- Over 40 seeds the standard error is calibrated: the mean of
  (error / stderr)² stays near the t-distribution's.
- Cancelling, a scene edit and a ghost toggle drop the job; a bad request
  throws and keeps nothing.

## channels

What each channel passes, and how much of the other sources' light leaks
into it. For a scene of several sources, such as the DAPI, EGFP and mCherry
lines of a fluorescence microscope, and a detector per channel.

```json
{"kind": "channels", "rays": 60000, "passes": 16, "params": {"channels": [
  {"name": "EGFP", "detector": 6, "sources": [2], "bandUm": [0.5, 0.55]}]}}
```

A channel has:

| Field | Meaning |
|---|---|
| `name` | Its name, unique in the request (optional; the detector's label, or `detector <id>`). |
| `detector` | The detector it reads, by id. |
| `sources` | The sources it is meant to see, by id (optional; every source). |
| `bandUm` | `[low, high]` in µm: only light detected in this band counts (optional; every wavelength). |

With no `params`, there is one channel per detector, seeing every source,
with no band.

The job traces each source alone, one after the other, so the light on a
detector is known by the source it came from. Each trace is the scene with
that one source, under the whole scene's settings. `rays` is split across
the sources as their own counts are: every source is sampled by the same
factor, so a source that emits four times the rays of another still does.
Each source traces the same `passes`.

A band is read off the detector's wavelength bins (5 nm wide below 1 µm). A
bin counts when its flux-weighted mean wavelength is in the band, ends
included, so a line counts exactly by its own wavelength, and a continuous
spectrum is cut to the nearest bin. Light past a detector's 256th bin is in
no band.

The result has:

- `sources`: per source its id, the launch `rays` it traced and the flux it
  `launched`.
- `channels`: per channel its `name`, `detector`, `label`, own `sources` and
  `bandUm`, and
  - `signal`: the flux from its own sources, in band;
  - `leak`: the flux from every other source, in band;
  - `ratio`: leak over signal, `null` when there is no signal. Its standard
    error is the first-order one.
- `crosstalk`: the table of `sources` by `channels`. `flux[s][c]` is the flux
  source `s` puts on channel `c`'s detector, in its band.

Every flux is the incident flux (W), not the detector's response-weighted
signal. Every number is `{"value", "stderr"}`. The sources are traced
independently, so a pass's signal is the sum of its sources' readings in
that pass, and the spread of those sums is the signal's error.

```json
"result": {
  "sources": [{"source": 1, "rays": 1024, "launched": 1.0},
              {"source": 2, "rays": 1024, "launched": 1.0}],
  "channels": [{"name": "red", "detector": 7, "label": "", "sources": [2],
                "bandUm": null,
                "signal": {"value": 0.5, "stderr": 0.0},
                "leak":   {"value": 0.5, "stderr": 0.0},
                "ratio":  {"value": 1.0, "stderr": 0.0}}],
  "crosstalk": {"sources": [1, 2], "channels": ["red"],
                "flux": [[{"value": 0.5, "stderr": 0.0}],
                         [{"value": 0.5, "stderr": 0.0}]]}
}
```

`analysisBegin` also throws for a channel with no sources, a source listed
twice, a band that is not `0 < low < high`, two channels of one name, or an
empty channel list.

### What is checked

- Stepping one ray, 37, 1000 or all at once gives the same JSON.
- Each table entry equals the reference trace of that source alone, to the
  bit; a signal of every source is the column's sum, to the bit.
- Two beams side by side, each onto its own detector, read a signal of 1 and
  a leak of 0, both with no noise.
- A blue and a red beam split 50/50: behind an ideal short-pass the blue
  channel reads no leak; behind a long-pass that passes both, the red
  channel leaks the blue half, a ratio of 1. A band on the red line takes
  that leak out again.
- Two beams onto a detector smaller than both: over 40 seeds the standard
  errors of the signal, the leak and the ratio are calibrated, as for
  `detectorStats`.
- `rays` splits across sources as their own counts do.
- Each bad request throws and keeps nothing.

## uniformity

How even the light is over a region of one detector, read on a grid of
cells, with a noise target to trace down to.

```json
{"kind": "uniformity", "rays": 2000000, "passes": 64, "params": {
  "detector": 6, "cells": [20, 20], "regionMm": [[-5, 5], [-5, 5]],
  "target": {"metric": "cv", "stderr": 0.005}}}
```

| Field | Meaning |
|---|---|
| `detector` | The detector read, by id. |
| `cells` | `[across u, across v]`, at most 1024 along an axis and 65,536 in all. |
| `regionMm` | `[[u low, u high], [v low, v high]]` in the detector's local mm (optional; the face's whole grid). |
| `target` | `{"metric": "cv" or "minMax", "stderr": ...}`: stop once that metric's standard error is this small (optional; trace every ray). |
| `sampling` | `"forward"` or `"focused"` (optional; `"forward"`). See *Focused sampling* below. |
| `pilotRays` | The most rays a focused job's pilot traces, 4,096 to 16,777,216 (optional; a quarter of the job's `rays`, within those). Only with `"focused"`. |

`passes` must be at least 4. With a target, `rays` is the ray limit; ask for
64 passes, so the job has checks to stop at.

**Cells are the kernel's pixels.** The job traces the scene with the
detector's pixel grid set so each cell is a whole number of pixels: the
cells themselves for the whole face, and for a region a finer grid, up to
1024 pixels along an axis, whose edges land on the region's to within a
thousandth of a cell, or as near as 1024 pixels allow. `regionMm` in the
result is the region read; `regionAskedMm` the one asked for. A pixel grid
bins hits and moves no ray. A cell's irradiance is its flux over its area on
the face (flux per mm², relative unless the source is calibrated). A cell
off a round face is `null` and counts in no metric.

**Noise in, noise out.** Noise makes cells look less even than the light
is: their spread is wider, and the least and most of them lie further out.
So the passes are split into the even and the odd ones, whose noise is
independent:

- `cv`, the coefficient of variation across cells: its variance is the mean
  product of a cell's deviation in one half with its deviation in the other,
  over the product of the halves' means. Noise does not bias it. The CV is
  the root, 0 if noise leaves the variance at or below 0; its `stderr` is
  the distance up to the root of the variance plus one standard error, so an
  even field reads 0 with the noise it could hide.
- `minMax`: the least and most lit cells picked in one half and their ratio
  read in the other, both ways round, the mean of the two. Its error is
  conditional on the cells picked. When noise swamps the contrast the cells
  picked are not the true extremes, and it reads nearer 1 than the light.

The other numbers are the pooled ones from every pass traced, with
batch-means errors:

- `mean`: the mean irradiance over the cells;
- `falloff.edge` and `falloff.corner`: the mean irradiance of the border
  cells and of the four corners over that of the centre cells (the middle
  one, or the two or four of an even count). `null` under 3 × 3 cells.

**A cell with few hits says so.** The kernel counts hits per detector, not
per cell. `irradiance` holds, row-major with `u` fastest, each cell's
`value`, `stderr` and `litPasses`, the passes that put any light in it. A
cell lit in some passes and not all has too few hits per pass for its error
to be trusted; `cellsSparse` counts those, `cellsDark` the cells no pass
lit, and `medianCellRelStderr` is the typical cell's relative error.

**Stopping on the target.** A job with a target checks it after 8, 16 and
32 passes (powers of two, short of the last): if the metric's standard error
is at or below the target, the job stops there and its result is that of
the passes traced. A check reads whole passes only, so a job stops at the
same pass however it is stepped, and gives the same JSON. Few checks keep it
from stopping on a lucky low reading. `analysisStep` returns 1 when it
stops; `sampling` states the rays and passes traced.

A beam 24 mm square over a 20 mm square face, `rays` 256,000 in 64
passes, a target of 0.05 on the CV: met at the first check.

```json
"sampling": {"rays": 32000, "passes": 8, "raysPerPass": 4000, "stderr": "batchMeans"},
"result": {
  "detector": 1, "label": "", "hits": 22265,
  "cells": [8, 8], "regionMm": [[-10.0, 10.0], [-10.0, 10.0]],
  "regionAskedMm": null, "cellSizeMm": [2.5, 2.5],
  "irradiance": {"value": [0.001775, 0.00171, 0.00174, ...],
                 "stderr": [0.0000501, 0.0000344, 0.0000414, ...],
                 "litPasses": [8, 8, 8, ...]},
  "mean":   {"value": 0.0017395, "stderr": 0.0000035},
  "minMax": {"value": 0.9972, "stderr": 0.0374},
  "cv":     {"value": 0.0054, "stderr": 0.0118},
  "falloff": {"edge":   {"value": 1.0232, "stderr": 0.0145},
              "corner": {"value": 1.0448, "stderr": 0.0225}},
  "minCell": [2, 7], "maxCell": [7, 7],
  "cellsOnFace": 64, "cellsDark": 0, "cellsSparse": 0,
  "medianCellRelStderr": 0.0189,
  "stop": {"metric": "cv", "target": 0.05, "stderr": 0.0118,
           "reached": true, "passes": 8, "rays": 32000, "rayLimit": 256000}
}
```

`stop` is `null` without a target; `reached` is false when the ray limit
came first, and `stderr` is then the noise at the limit.

### Focused sampling

On a small region, forward tracing puts few rays in each cell: a tile a
twentieth of the face across, behind a lens, may get a handful of hits per
cell from millions of rays. `"sampling": "focused"` traces a pilot first,
finds the part of each source's sampling domain that sends light into the
region, and spends most of the rays there, each ray carrying the flux of
the part it samples, so the numbers mean what forward's do.

**The domain.** A source draws its origins from a unit square and its
directions from another, each through a map that keeps the source's own
measure: area for a rectangle or a disc, solid angle for a cone, projected
solid angle for a Lambertian, power for a sun or a radial profile. A
rectangle of either square holds exactly its area's share of the light.
The origins of a point and a single direction have no square to cut, nor
do the v1 legacy line and fan; a source with neither is traced as it is.

**The pilot.** For each source, rounds alternate between its directions and
its origins, two of each, directions first (the optics take a narrow cone
of a wide source, wherever the region is). A round cuts the box so far
8 × 8 and traces the 64 windows with equal rays, the scene with that source
alone, one window per kernel block, so each block's readout is one window's
light into the region. It repeats with twice the rays until the region has
seen about 32 hits (a source's first round) or 128 (the others); then the
windows holding all but a thousandth of the light, widened by one window on
each side, are the new box. The pilot stops where it is when its budget
(`pilotRays`) cannot hold the next repeat. Its light only chooses the
boxes: it is in no number of the result.

**The trace.** Each cut source is traced as a partition of its domain: the
box (origins' box × directions' box) and the rest cut into up to eight
rectangles. Every piece is a source over its window with `flux × measure`,
spread evenly over its rays. The box takes nine tenths of the rays; the
rest, a tenth between them by measure and at least 16 each. The pieces
cover the domain once, so the estimate's expectation is forward's: no light
is lost and none counted twice, whatever the pilot found. Each pass shifts
every piece's points afresh, as forward does, so the standard errors come
from the passes as before.

**What could go wrong.** Bias, no: a box that misses light leaves that
light to the rest's tenth of the rays, so it is noisier, not lost (a test
puts the box in the wrong corner and reads the right flux). The risk is
noise. A ray in the rest carries about `9 × (1 − share) / share` times the
flux of one in the box (`share` is `domainShare`), so light the pilot
missed comes as rare, heavy hits; if it is rare enough that no pass sees
it, the standard errors do not show it either, as with forward on light it
rarely samples. The pilot keeps that unlikely: it reads enough hits per
round, keeps all but a thousandth of the light seen, and widens each box by
a window.

**What it costs and gains.** The pilot's first round needs about 32 hits in
the region from the whole domain: some 32 over the share of the light that
reaches it. On a 1 mm tile of a 24 mm beam, 262,144 rays in all (a quarter
to the pilot) give cell errors 7 to 10 times smaller than forward's, the
error forward reaches with 50 to 90 times the rays. On a 2 mm tile of a
lens imaging a Lambertian disc, 524,288 rays in all give errors 3.3 to 4.2
times smaller (11 to 17 times the rays). Rays through the optics cost more
to trace than rays that miss them, so time gains less than rays.

`sampling` in the result says what was done:

```json
"sampling": {"rays": 393248, "passes": 16, "raysPerPass": 24578, "stderr": "batchMeans",
  "mode": "focused", "pilotRays": 98304, "defensiveShare": 0.1,
  "pilot": {"rays": 98304, "budget": 131072, "budgetSpent": false,
            "rounds": [{"source": 0, "dimension": "angular", "repeats": 3, "hits": 42.0,
                        "box": [[0.0, 0.25], [0.0, 1.0]]}, ...]},
  "focus": [{"source": 0, "focused": true,
             "spatial": [[0.0, 0.875], [0.0, 1.0]], "angular": [[0.0, 0.0625], [0.0, 1.0]],
             "domainShare": 0.0547, "rayShare": 0.9, "pieces": 3}]}
```

`rays` are the job's own, the pilot's apart. `spatial` and `angular` are the
boxes on the unit squares (`null` where the source has none to cut);
`domainShare` is the share of the source's light they hold, `rayShare` the
share of its rays they get. A source not cut says why, as `"reason"`:
`"nothing to cut"`, `"the whole domain reaches the region"`, `"the pilot ran
out of rays before it saw enough light"` or `"too few rays to cut"`. With no
source cut, the job's numbers are forward's to the bit. While the pilot
runs, `analysisProgressJSON`'s `rays` counts its budget; once it is done,
the rays it traced. A focused job stops on a target as a forward one does.

`analysisBegin` also throws for fewer than 4 passes, a cell count of 0 or
past the limits, a region off the face's grid or not `low < high`, a region
with no cell on the face, a target on another metric, a target that is
not above 0, a `sampling` other than the two, `pilotRays` without
`"focused"`, or `pilotRays` out of its range.

### What is checked

- Stepping one ray, 7, 37, 1000 or all at once gives the same JSON, with a
  target or without, stopped early or at the limit.
- Over the whole face, each cell's irradiance is the kernel's pixel flux
  over its area, to the bit.
- A beam wider than the face reads a CV of 0 and a min/max of 1, and edge
  and corner falloffs of 1, within 3 standard errors; four times the rays
  bring the errors down by half or more (the sampling is stratified).
- A beam over half the region reads a CV of 1, a min/max of 0 with no
  noise, and half the beam's irradiance.
- A beam edge through a cell's middle: over 30 seeds the CV's standard
  error is calibrated, as for `detectorStats`.
- A loose target stops at 8 of 64 passes with `reached: true`; an
  impossible one runs every ray with `reached: false`.
- A tile of the face is read on a grid snapped to its edges.
- A sparse field counts the cells some pass missed.
- Each bad request throws and keeps nothing.
- Focused and forward read the same mean, cells, CV and min/max within
  their combined errors, on a beam over a small tile and on a lens imaging a
  Lambertian disc onto one; on the beam the cells also read the beam's
  known irradiance. Focused's cell errors are over 3 and 2 times smaller for
  the same rays, the pilot's included (7 to 10 and 3.3 to 4.2 times over 12
  seeds).
- A focused job gives the same JSON stepped one ray, 37, 1000, all at once
  or unevenly; so does one whose pilot is too small to see the tile.
- `"sampling": "forward"` reads as the request without it, to the bit, and
  a focused job with nothing to cut reads forward's numbers to the bit.
- A box in the wrong corner loses no light.

## budget

Where the light went: every launched watt by the sink it ended in, each
detector's catch, and the parts that lost it.

```json
{"kind": "budget", "rays": 16384, "passes": 8, "params": {"bySource": false}}
```

| Field | Meaning |
|---|---|
| `bySource` | Trace each source alone, and give each its own budget beside the scene's (optional; false). Costs no extra rays: `rays` is split across the sources as for `channels`. |

The numbers are the kernel's ledgers, read as they are. The job turns on the
object ledger, which books each removal against the part where it happened;
it changes no other number, so the totals equal the reference trace's
ledger to the bit.

The result has:

- `launched`: the flux launched (W).
- `totals`: the seven sinks, each `{"value", "stderr"}`. They do not
  overlap, and together they are everything that left the light:

| Sink | What ended there |
|---|---|
| `detected` | Light a stopping detector caught. A probe detector lets light on and is no sink. |
| `absorbedSurface` | Absorbed at a face: a filter, a coating, a black face, a beam splitter's loss. |
| `absorbedVolume` | Absorbed in a body's bulk, or in an absorbing medium. |
| `blocked` | Stopped by an aperture's mask. |
| `escaped` | Left the scene bounds. |
| `truncated` | Culled by a limit: depth, ghost depth, branch count or the flux threshold. `branches` says which by count. |
| `numerical` | Lost to a numerical failure. |

- `shares`: each sink over `launched`.
- `closure`: `accounted`, the sum of the sinks; `residual`, launched less
  that; `relative`, its size over launched; `parts` and `partsResidual`, the
  same for the parts' removals. The kernel books every removal once, so both
  close to rounding (under 1e-12 of launched in the tests).
- `detectors`: per detector its id, `label`, `terminates`, `hits`, the
  incident `flux` with its error, and its `share`. A probe's flux is light
  that passed through.
- `parts`: per part `object` (its id), `kind` (`surface`, `body`,
  `aperture`, `detector`, or `source` for the launch), `label`, and what it
  did to the light: `hits` (a count), `arrived` (the flux arriving at it),
  `lost` (absorbed or blocked there) and its `lostShare`, and the light it
  removed every way: `absorbedSurface`, `absorbedVolume`, `blocked`,
  `detected`, `escaped`, `truncated`, `numerical`. Each flux is
  `{"value", "stderr"}`; `hits` and `lostShare` are plain numbers. Sorted
  by `lost`'s value, largest first.
- `branches`: the branches that ended in each way, as counts.
- `sources`, with `bySource` only: per source its `source` id and `rays`,
  and the same budget for that source alone.

**Who a loss is booked to.** Absorption at a face is booked to that face,
a block to its stop, a catch to its detector. Light that leaves the scene,
is culled, or is absorbed in a bulk on the way is booked to the part it last
left, so the bulk of a lens is the lens's, and a ghost that leaves the scene
is the face that reflected it. Light that meets nothing is booked to the
launch, the `source` row: its source's id when it was traced alone or is the
only one, else `null`.

**A body's faces.** A body's row adds its faces up, and `faces` gives each
by its `patch`. `arrived` and `hits` for a body are summed over its faces,
so light through a lens arrives twice: once at each face.

**Errors.** The totals, the detectors and the parts, faces included, carry
batch-means errors. A part's error comes from each block's object ledger,
added up pass by pass the same way the totals come from each block's
ledger; a pass that never met the part reads 0 for it. The values are the
pooled ones from the merged trace, the same to the bit as without the
errors.

**Along a path.** `arrived` is the flux that reached each part, from any
direction and by any route, ghosts included. The kernel does not book the
order the light met the parts in, so the budget gives no sequence. The
event log has it, ray by ray, but a job does not keep it.

A beam through an absorbing lens, a stop of 2 mm radius, a filter that
transmits 30% and onto a detector, ghosts on:

```json
"result": {
  "launched": 1.0,
  "totals": {
    "detected":        {"value": 0.22789,  "stderr": 0.00019},
    "absorbedSurface": {"value": 0.53174,  "stderr": 0.00044},
    "absorbedVolume":  {"value": 0.07452,  "stderr": 0.0000063},
    "blocked":         {"value": 0.09015,  "stderr": 0.00064},
    "escaped":         {"value": 0.07570,  "stderr": 0.00000082},
    "truncated":       {"value": 1.32e-7,  "stderr": 2.5e-10},
    "numerical":       {"value": 0.0,      "stderr": 0.0}},
  "shares": {"detected": 0.22789, "absorbedSurface": 0.53174, ...},
  "closure": {"accounted": 0.9999999999999997, "residual": 3.3e-16,
              "relative": 3.3e-16, "parts": 0.9999999999999997,
              "partsResidual": 3.3e-16},
  "detectors": [{"detector": 8, "label": "", "terminates": true, "hits": 16535,
                 "flux": {"value": 0.22789, "stderr": 0.00019}, "share": 0.22789}],
  "parts": [
    {"object": 7, "kind": "surface", "label": "", "hits": 17161,
     "arrived":         {"value": 0.75962, "stderr": 0.00063},
     "lost":            {"value": 0.53174, "stderr": 0.00044},
     "lostShare": 0.53174,
     "absorbedSurface": {"value": 0.53174, "stderr": 0.00044},
     "absorbedVolume":  {"value": 0.0,     "stderr": 0.0},
     "blocked":         {"value": 0.0,     "stderr": 0.0},
     "detected":        {"value": 0.0,     "stderr": 0.0},
     "escaped":         {"value": 0.0,     "stderr": 0.0},
     "truncated":       {"value": 2.3e-8,  "stderr": 3.3e-10},
     "numerical":       {"value": 0.0,     "stderr": 0.0}},
    {"object": 6, "kind": "aperture", "lost": {"value": 0.09015, "stderr": 0.00064}, ...},
    {"object": 5, "kind": "body", "arrived": {"value": 1.92219, "stderr": 0.0000066},
     "lost": {"value": 0.07452, "stderr": 0.0000063}, ...,
     "faces": [{"patch": 1, "arrived": {"value": 1.03478, "stderr": 0.00000041}, ...},
               {"patch": 3, "arrived": {"value": 0.88741, "stderr": 0.0000062}, ...}]},
    {"object": 8, "kind": "detector", "detected": {"value": 0.22789, "stderr": 0.00019}, ...}],
  "branches": {"detector": 16535, "blocked": 24496, "escaped": 56647,
               "fluxThreshold": 17010, "maxDepth": 0, ...}
}
```

`analysisBegin` throws for an unknown field in `params` or a `bySource`
that is not true or false, besides what it throws for every kind.

### What is checked

- Stepping one ray, 37, 1000 or all at once gives the same JSON, whole and
  by source.
- With ghosts on and a depth limit of 3, so every sink but `numerical` is in
  play, the sinks and the parts close to 1e-12 of launched, the stopping
  detectors add up to `detected`, and each total equals the reference
  trace's ledger to the bit. Each part's values, and the lens's faces',
  equal the reference trace's object ledger to the bit, and the lens's and
  the stop's losses have a non-zero error.
- An ideal filter that transmits 30% reads 0.7 absorbed at it and 0.3
  detected, with no noise, in the totals and part by part; it heads the
  parts.
- A square beam of half-width 4 mm through a stop of radius 2 mm reads
  `blocked` 1 − π/16 within 5 standard errors, all of it at the stop,
  whose error is the total's.
- A beam that misses everything reads `escaped` 1, booked to the launch.
- By source, each source closes on its own, and the scene's budget is
  theirs added up.
- Each bad request throws and keeps nothing.

## fluorescence

What the dyes in the scene absorb of the excitation, what they emit, and
what of that emission each detector receives through the real optics, beside
the excitation that reaches each detector directly.

```json
{"kind": "fluorescence", "rays": 64000, "passes": 16, "params": {
  "voxels": [16, 16, 16], "emissionShare": 0.5}}
```

The dyes are in the scene: a body whose absorption is `Dyes` holds them, each
with its concentration, its ε and absorption curve, and, if it fluoresces,
its quantum yield and emission spectrum
([ocanvas-format-v3.md](ocanvas-format-v3.md), "Dyes in a body"). With no
`dyes` in the request the job takes every dye with a quantum yield in every
body.

| Field | Meaning |
|---|---|
| `dyes` | Optional. Absent: every dye in the scene that fluoresces. Given: at least one entry, each a pick or a dye of its own (below). |
| `dyes[].body` | A pick: the dyes in this body, by object id. A dye of its own: the body it fills. |
| `dyes[].name` | A pick: the dye of this name. A dye of its own: its name in the result, unique in the request (optional; the body's label, or `body <id>`). |
| `dyes[].quantumYield` | A dye of its own: photons emitted per photon absorbed, in (0, 1]. |
| `dyes[].emission` | A dye of its own: `{"lambdaUm": [...], "weight": [...]}`, the relative number of photons emitted at each wavelength, each sample one band: as many weights as wavelengths, at least one, wavelengths increasing, none below 0 and not all 0. Several wavelengths are a continuous spectrum: each emitted ray draws one, as often as its power says. |
| `voxels` | The grid the absorbed light is binned on before it is emitted again: one count for every axis, or `[x, y, z]`, over the body's world bounding box; 1 to 1024 along an axis and 65,536 in all (optional; 16 a side). |
| `emissionShare` | The share of `rays` the emission traces take, strictly between 0 and 1 (optional; ½). |

**A pick** gives `body`, `name` or both, and takes every dye of the scene
with a quantum yield that matches. Picks may overlap; a dye is taken once.

**A dye of its own** is the older form, kept for a client that still writes
it: `body`, `quantumYield` and `emission` all given, on a body whose
absorption is not `Dyes`. The body's whole absorption is the dye's (for a
dye, `ln 10 · ε(λ) · c` per mm, as a `Tabulated` model). The job runs it
under the same rules as a dye in the scene, so `quantumYield` counts photons
and `emission` photons: its numbers differ from the older job's by the
photon energy below. Both forms may stand in one request; a body that holds
its dyes in the scene refuses a dye of its own.

### The physics

Excitation light enters a dye body. The body absorbs it by Beer–Lambert with
its absorption `α(λ)`, and of what it absorbs at `λ`, dye `k` takes the share
`α_k(λ) / α(λ)`; the background takes the rest. The background, and a dye
without a quantum yield, emit nothing.

A dye emits `quantumYield` photons per photon it absorbs. Of power `P`
absorbed at `λ_abs` it emits

`quantumYield · Σ(P · λ_abs) · Σ_i p_i / λ_i`

watts, with `p` its emission's photon spectrum normalized to sum 1: each
photon emitted at `λ_i` carries `λ_abs / λ_i` of the energy of the photon
absorbed. With FPbase's spectra that is 7.0% below `quantumYield` times the
power for EGFP excited at 488 nm, and 16.4% below for DAPI at 405 nm. The
light starts at the point of absorption, the same in every direction over
4π, unpolarized, with the power spectrum `p_i / λ_i`, normalized. It is
traced on through the optics like any other light: lenses, filters,
dichroics, stops and the camera.

### Two stages, and why they are one trace

Linear fluorescence is a sum over the points where light is absorbed. The
emission from a point is proportional to the power absorbed there, and how
it travels on does not depend on how the excitation got there. So tracing
the excitation and re-emitting at every absorption in one trace, and
tracing the two apart, as below, have the same expectation:

1. **Excitation.** Each source is traced alone, so what each puts into each
   dye, and what each leaks onto each detector, is known by source. The
   kernel records where each dye body absorbs, and each block's absorption is
   binned, pass by pass, on the dye's voxels as the block comes in.
2. **Emission.** Once every excitation block is in, each pass of each dye
   becomes a scene of its own: the scene with its sources replaced by one
   point source per lit voxel, at the flux-weighted centroid of what the
   voxel absorbed, emitting over the whole sphere (a cone of half-angle π),
   with the dye's power spectrum and the flux the rule above gives the
   voxel's absorption, each deposit at its own wavelength. The excitation
   sources are not in it. The rays a pass of
   a dye gets go to its voxels by power, at least one each and a square
   number each, so every ray carries about the same flux and each voxel's
   directions are a full stratified grid of the sphere.

A point inside a body starts in that body's medium, so the dye's own
absorption takes its share of the emission on the way out, as it takes its
share of the excitation on the way in: the inner-filter effect, in both
stages. Nothing about transport changes: the emission is traced from
ordinary sources.

The excitation's ray count is `rays × (1 − emissionShare)`, split across
the sources as for `channels`; the emission's is `rays × emissionShare`,
split evenly across the dyes, and then across each dye's lit voxels. Without
`rays`, the excitation traces the scene's own count and the emission
`emissionShare / (1 − emissionShare)` times that.

**The errors include both stages.** Emission pass `p` is built from
excitation pass `p`'s own absorption, so each pass is an independent
estimate of the whole chain, and the batch-means standard error of anything
emitted carries the excitation's noise as well as the emission's. `sampling`
says so: `"stderrIncludesExcitation": true`.

### What is ignored

- **Re-emission.** Emission absorbed again by a dye (its own or another) is
  lost: it is not emitted a second time. With a small Stokes shift and a
  dense dye this underestimates the emission.
- **Dipole orientation and polarization memory.** Every emission is
  isotropic and unpolarized; a dye that remembers the excitation's
  polarization, or emits with its dipole's pattern, is not modelled.
- **Saturation and photobleaching.** The response is linear: twice the
  excitation gives twice the emission, at any power, for any time.
- **Emission near an interface.** A dipole close to a surface emits
  differently (into the denser medium, and into evanescent waves); here a
  point emits the same into every direction wherever it is.

### Where the emission starts: the binning

The one approximation the stages add is where in its voxel the light is
emitted: at the centroid of the absorption, not spread over where each
watt was taken. Every voxel emits exactly its own absorbed power, so the
emitted total is exact; only the start of the light moves, by less than a
voxel. A number that depends smoothly on where the light starts (the flux
into a detector, say) is off by the second order in the voxel's size.

Measured on a 10 mm bar of dye lit evenly along its length, with a 5 mm
square detector 1.5 mm from it beside its first half (a severe case: the
detector's solid angle changes fast along the bar), against the analytic
answer, 160,000 rays in 8 passes:

| Voxels along the bar | Voxel | Bias | ± |
|---|---|---|---|
| 1 | 10 mm | +12.8% | 0.4% |
| 2 | 5 mm | +6.6% | 0.2% |
| 4 | 2.5 mm | +2.2% | 0.3% |
| 8 | 1.25 mm | +0.2% | 0.2% |
| 16 | 0.625 mm | −0.2% | 0.3% |
| 32 | 0.31 mm | −0.1% | 0.2% |
| 64 | 0.16 mm | −0.1% | 0.2% |

A voxel under the distance from the dye to what reads it leaves a bias
below the noise. For a dye seen through an objective, a voxel under the
depth of field and the field of one camera pixel keeps the image's light
where it belongs.

**The kernel's steps.** The kernel books a segment's bulk absorption at the
middles of four equal steps along it. So along one long path through the
dye, the emission starts at those four points, however fine the voxels:
down a 10 mm bar lit end-on, at 1.25, 3.75, 6.25 and 8.75 mm. Beside that
bar the job reads +2.6% over a continuous line, which is what emission from
the four points gives. A path of a millimetre or less through the dye (a
thin sample, a sheet crossing it) puts the steps a quarter of a millimetre
apart or less. Finer steps would take a kernel option; the job does not
change how the kernel deposits.

### The result

- `dyes`: per dye its `name` (the dye's own, with ` (<body id>)` added
  when two bodies hold one name), `body`, `label`, `dye` (its name in the
  body, `null` for a dye of its own), `quantumYield`, and
  - `absorbed`: the excitation power it absorbed (W), its share of the
    body's;
  - `emitted`: the emission power launched,
    `quantumYield · Σ(absorbed · λ_abs) · Σ_i p_i / λ_i` pass by pass;
  - `bySource`: per source its `source` id, what it `absorbed` of that
    source, and `lines`, by wavelength bin (`lambdaUm`, `meanLambdaUm`,
    `absorbed`);
  - `voxels`, `voxelSizeMm`, `voxelsLitPerPass`, and the `emissionRays`
    its emission traced.
- `sources`: per source its id, the launch `rays` it traced and the flux it
  `launched`.
- `detectors`: per detector its id, `label`, and
  - `emission`: the emission received, every dye's: the incident `flux`,
    the response-weighted `signal` (the detector's QE), `hits`, and `lines`
    by wavelength bin (`lambdaUm`, `meanLambdaUm`, `flux`);
  - `excitation`: the excitation that reached it directly, every source's:
    its `flux`, `signal` and `hits`. The leak through the filters.
- `emission`: the table of `dyes` by `detectors`: `flux[d][j]` and
  `signal[d][j]`, what dye `d`'s emission puts on detector `j`.
- `excitation`: the table of `sources` by `detectors`: `flux[s][j]` and
  `signal[s][j]`, the excitation of source `s` on detector `j`.

The two tables have the shape of `channels`' crosstalk, so a step that reads
channels over fluorescence takes them as they are. Every flux is
`{"value", "stderr"}`; `hits` are counts. A dye that absorbed nothing in a
pass traces no emission for it, and reads zero there.

`sampling` covers both stages: `rays` and `raysPerPass` are their sum,
`excitation` and `emission` each give their own `rays` and `raysPerPass`
(and the emission its `traces` and `voxelSources`, summed over passes), and
`stderrIncludesExcitation` is true. `analysisProgressJSON` counts both
stages' rays, the emission's as planned once the excitation is in; its
`passesDone` is the mean of the two stages'.

A 2 mm beam at 488 nm through a 1 mm slab of dye (α 0.4 per mm, quantum
yield 0.8), a camera behind it on the axis (detector 2) and a detector
beside the slab (3), 16,000 rays in 4 passes, `"voxels": [4, 8, 8]`:

```json
"sampling": {"rays": 16126, "passes": 4, "raysPerPass": 4031, "stderr": "batchMeans",
  "excitation": {"rays": 8000, "raysPerPass": 2000, "traces": 1},
  "emission": {"rays": 8126, "raysPerPass": 2031, "traces": 4, "voxelSources": 256, "dyes": 1},
  "stderrIncludesExcitation": true},
"result": {
  "dyes": [{"name": "dye", "body": 1, "label": "", "dye": null, "quantumYield": 0.8,
            "absorbed": {"value": 0.32967995, "stderr": 0.0},
            "emitted":  {"value": 0.23405152, "stderr": 3.0e-17},
            "bySource": [{"source": 0, "absorbed": {"value": 0.32967995, "stderr": 0.0},
                          "lines": [{"lambdaUm": 0.4875, "meanLambdaUm": 0.488,
                                     "absorbed": {"value": 0.32967995, "stderr": 0.0}}]}],
            "voxels": [4, 8, 8], "voxelSizeMm": [0.25, 0.75, 0.75],
            "voxelsLitPerPass": 64.0, "emissionRays": 8126}],
  "sources": [{"source": 0, "rays": 8000, "launched": 1.0}],
  "detectors": [
    {"detector": 2, "label": "",
     "emission": {"flux":   {"value": 0.0040623, "stderr": 0.00035},
                  "signal": {"value": 0.0040623, "stderr": 0.00035}, "hits": 142,
                  "lines": [{"lambdaUm": 0.5425, "meanLambdaUm": 0.54,
                             "flux": {"value": 0.0010940, "stderr": 0.00022}}, ...]},
     "excitation": {"flux":   {"value": 0.67032, "stderr": 0.0},
                    "signal": {"value": 0.67032, "stderr": 0.0}, "hits": 8000}},
    {"detector": 3, "label": "",
     "emission": {"flux": {"value": 0.015641, "stderr": 0.00060}, ...},
     "excitation": {"flux": {"value": 0.0, "stderr": 0.0}, ...}}],
  "emission": {"dyes": ["dye"], "detectors": [2, 3],
               "flux": [[{"value": 0.0040623, "stderr": 0.00035},
                         {"value": 0.015641,  "stderr": 0.00060}]],
               "signal": [[...]]},
  "excitation": {"sources": [0], "detectors": [2, 3],
                 "flux": [[{"value": 0.67032, "stderr": 0.0},
                           {"value": 0.0,     "stderr": 0.0}]],
                 "signal": [[...]]}
}
```

The slab absorbs 1 − e^−0.4 = 0.32968 of the beam, and passes the rest to
the camera as leak; the beam is even and the slab flat, so neither has
noise. The request defines the dye (the older form), with photons 1 : 2 : 1
at 0.54, 0.55 and 0.56 µm: it emits 0.8 · 0.32968 · 0.488 ·
(0.25/0.54 + 0.5/0.55 + 0.25/0.56) = 0.23405, 0.8874 of the yield times
the power.

`analysisBegin` also throws for no dye to trace (none in the scene and none
in the request, or `"dyes": []`), a pick that matches no dye of the scene
(and says so when the dye it names absorbs only), a pick that names neither
a body nor a dye, a dye of its own on a body the scene does not have, on a
body that holds its dyes, on a body that absorbs nothing, or on a body named
twice, a dye of its own without both a quantum yield in (0, 1] and an
emission spectrum as above, two dyes of one name, a voxel grid out of its
limits, an `emissionShare` not strictly between 0 and 1, or a scene with no
detector.

### What is checked

- Stepping one ray, 37, 1000 or all at once gives the same JSON.
- What a dye absorbed equals the kernel's bulk deposit in it, tracing the
  source alone at the same rays, to the bit; what it emits is the quantum
  yield times that times `λ_abs · Σ p_i / λ_i`, in value and in error, to
  rounding.
- One emission line: a dye absorbing 0.32968 at 488 nm with quantum yield
  0.6 and its line at 520 nm emits 0.6 · 0.32968 · 0.488/0.52 = 0.18564,
  whether the scene holds it or the request defines it.
- With no list, the job takes every dye of the scene with a quantum yield:
  in a slab with two such dyes, a stain and a background (0.3, 0.1, 0.2 and
  0.05 per mm), each dye absorbs its share `α_k / α` of `1 − e^−0.65`
  exactly, the stain's share emits nothing, and the camera's leak is
  `e^−0.65`. Picks by body, by name and by both take the dyes they name;
  two bodies holding one name stay two dyes.
- A slab 1 mm thick in a collimated beam absorbs `1 − exp(−αd)`, for α of
  0.05, 0.4 and 2 per mm, and the rest reaches the camera as leak.
- A dye 0.2 mm across, five detectors around it 20 mm off: each catches
  the square's solid angle over 4π of the emission, within 5 standard
  errors, at the emission's wavelengths, and no excitation.
- A source off the dye's absorption band excites nothing: it absorbs 0 and,
  alone, the dye emits 0 and no emission is traced.
- A short-pass that blocks the emission band in front of the camera leaves
  it no emission, while the excitation it passes is still read as leak; a
  detector out of the filter's way still sees the emission.
- The binning converges on the analytic answer as the voxels shrink, each
  halving cutting the bias, and under the noise from 16 voxels along the bar
  (the table above); end-on, the job reads the kernel's four deposit points.
- Each bad request throws and keeps nothing; the same behind `analysisBegin`.

## Dye light in the live view

Not an analysis: a picture of the light the dyes emit, drawn with the
settled 3D view. Its numbers are the `fluorescence` analysis above.

```text
setDyeLight(on)     the switch; off by default
dyeLight()          -> the switch
traceWorld3D()      -> the direct segments, then the dye light's
traceWorld3DTags()  -> one tag per segment of the last traceWorld3D buffer
dyeLightJSON()      -> the dyes and light sources the tags count, and what
                       the dye light of the last traceWorld3D did
```

With the switch on, `traceWorld3D` gives the direct segments exactly as
with it off, then the dye light's segments in the same eleven floats
`[ax, ay, az, bx, by, bz, r, g, b, flux, flags]`, coloured by wavelength,
with flags bit 3 (value 8) set; TIR (2) and ghost (4) keep their meaning.
`traceWorld3DTags` gives one `u32` per segment, in the buffer's order: bits
0–15 the index of its light source in the scene's `sources` (`0xFFFF` when
unknown); bits 16–31 0 for direct light, and for dye light the index of the
dye in `dyeLightJSON().dyes` plus 1. For dye light the light source is the
one that excited the dye.

```json
{"on": true,
 "dyes": [{"index": 0, "body": 26, "name": "EGFP", "source": "fpbase:egfp"},
          {"index": 1, "body": 26, "name": "DAPI", "source": "fpbase:dapi-default"}],
 "sources": [{"index": 0, "id": 23}],
 "rays": 2164, "segments": 45127, "ms": 23.6,
 "notes": ["dye \"DAPI\" in body 26 absorbed no light",
           "730 branches of dye light stop at the picture's limit of 32 interactions"]}
```

`on` says whether the last `traceWorld3D` drew the dye light; `dyes` are
the dyes that fluoresce (`body` the id of the body that holds the dye,
`source` where its data came from) and `sources` the scene's light sources,
each in the order the tags count them; `rays` the dye rays traced,
`segments` the dye segments drawn, `ms` what the dye light took (binning and
tracing); `notes` short facts: a dye that absorbed no light, a light source
that excites no dye, a dye without a quantum yield, no dye that fluoresces
in the scene. With the switch off, `on` is false, the lists are the scene's
and the rest is zero or empty.

**How.** There is no second excitation trace. With the switch on, the
settled trace itself (the f64 reference) records where the bodies with a dye
that fluoresces absorb, and each deposit names its light source, so one
trace of every source tells what each puts into each dye. The deposits are
binned as the trace goes, so a long trace holds none of them. The first
`traceWorld3D` after it emits each (light source, dye) pair's absorption by
the rule of `fluorescence`, from the same code (`oc_analysis::emission`):
the dye's share `α_k / α` of each deposit, one point source per lit voxel
at the centroid of its absorption, over 4π, with the dye's power spectrum
and power `quantumYield · Σ(P · λ_abs) · Σ_i p_i / λ_i`. A few thousand rays
of it are traced, and the dye light is kept with the reference.

**The picture's choices** (`oc_analysis::dye_light`):

- 2048 dye rays a frame in all, shared over the pairs by the power each
  emits, and over a pair's lit voxels by power, at least one each.
- 12 voxels along the longest side of a dye body's box, the other sides in
  proportion, at least one: one voxel across a thin layer. Coarser than the
  analysis's 16 a side, which only moves where in its voxel the light
  starts.
- At most 32 interactions for a dye ray (never more than the scene's own
  depth): light emitted in a thin layer under a cover glass is held there by
  total internal reflection and would zig-zag to the depth limit. A note
  counts the branches stopped there.
- A floor of its own: a dye segment is drawn when its flux is at least
  1e-5 of the brightest dye segment's. Dye light is a thousandth of the
  excitation or less, so the direct light's floor (1e-5 of the brightest
  direct segment) would drop all of it. The flux in the buffer is the true
  flux, that dim beside the direct light: a view scales it on its own.
- The dye light's trace reads no detector, so each detector of its scene
  has one cell: a camera's pixel map, cloned into each of a trace's 64
  blocks, costs more than the rays, and no path depends on it.

**What it is not.** Every detector number (`detectorResultJSON`, the hits,
the maps) stays direct light only. The drag preview (`traceWorld3DFast`,
the GPU preview) and the 2D projection (`traceProjected3D`) draw no dye
light. No absorbed light gives no dye light: a light source that is off,
blocked, or outside the dye's absorption band puts nothing in, and a dye
without a quantum yield (a stain) emits nothing.

**The reference it comes from.** The switch moves no revision. Turning it
off never traces again. Turning it on after a reference traced with it off
traces that reference again, to record what the dyes absorb; its numbers
come out the same, to the bit. `referenceBegin` with the switch on begins a
trace that records them, and `referenceStep` bins them 4096 rays at a time;
a trace begun with the switch off is not dropped when it goes on. A
reference a pool of workers added up holds no deposits, so with the switch
on `traceWorld3D` traces it again, whole, in its worker.

**Cost.** Native, release, one fresh process per trace, median of 7: the
sample try scene (one LED of 512 rays, EGFP and DAPI in a 10 µm layer under
a cover glass, a 1024 × 683 camera) 199 ms off and 223 ms on, of which the
dye light 24 ms; with a second light source, 365 and 396 ms; with no dyes,
the same off and on; the try scene at 65,536 rays, 3.85 s and 3.97 s, with
9 MB more at the peak. The settled trace's time in that scene is mostly the
camera's pixel map.

### What is checked

- With the switch off, `traceWorld3D` gives the buffer the build before the
  switch gave, byte for byte (on the three timing scenes); with it on, the
  first segments are that buffer, and the rest carry flag 8 and their tags.
  Off again draws the off buffer without tracing again; on again draws the
  dye light it kept. A reference stepped in batches of 37 rays gives the
  picture a whole trace gives, to the bit, and the same scene twice the
  same buffer and tags.
- What a dye absorbed of a light source is the kernel's deposit in its body
  from that source traced alone, to the bit; two dyes in one body take
  `α_k / α` of it; one emission line at 520 nm emits
  `quantumYield · absorbed · 0.488 / 0.52`, and a spectrum
  `quantumYield · absorbed · 0.488 · Σ p_i / λ_i`, each at its own
  wavelengths.
- Two light sources split the tags of the direct light and of the dye light
  each excites; a third off the dye's band excites nothing and a note says
  so.
- A source off the band, one a stop blocks, one with no flux, a stain, and
  a scene with no dye give no dye segments, and the notes say why.
- Dye light far dimmer than the floor of the direct light is drawn; light
  held in a plate by total internal reflection stops at 32 interactions.
- `detectorResultJSON` is the same with the switch on and off, and the drag
  preview draws no dye light.
