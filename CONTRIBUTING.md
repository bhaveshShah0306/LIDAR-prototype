# Contributing to Rear Alert

Thanks for helping. This is Bhavesh's personal learning project: a rear-facing camera on a
scooter that detects and tracks the traffic behind and warns the rider (left/right lights) when
a vehicle comes close or closes in fast. Despite the repo name, there is **no LIDAR**: it is
camera-only.

The most useful contribution is **finding misfits and gaps**: wrong assumptions, leakage,
bugs that pass tests by luck, metrics that flatter. Pointing them out is as valuable as fixing
them, because the point of the project is for Bhavesh to learn.

## How we work
- **Issues first.** For any gap you find, open an issue: what you saw, how to reproduce it,
  and (if you have one) a proposed fix. Small obvious fixes can go straight to a PR.
- **Branches + pull requests**, never direct commits to `main`. Bhavesh reviews and merges.
  Please explain the *why* in the PR description; he will read the code line by line.
- **Measured results over claims.** If a change is meant to improve a number, show the number
  before and after, on the same ride.
- **Test a hypothesis with data before building a fix for it.**

## Setup
- Python 3.10, managed with [uv](https://docs.astral.sh/uv/):
  ```
  uv sync
  uv run python pipeline/<script>.py <args>
  ```
- Each script's docstring explains its inputs, outputs and usage.
- In a REPL: `import sys; sys.path.insert(0, "pipeline")`, then import modules by name.
- Behind an HTTPS-inspecting proxy: set `UV_SYSTEM_CERTS=true`.

## Data and models (not in git)
`data/`, `models/`, `*.pt` and `*.mp4` are gitignored. Ask Bhavesh for a private share of:
- `models/fgvd_v2.pt` (the fine-tuned detector),
- ride folders under `data/rides/<ride>/` (video + `meta.json`, or just the Parquet files if
  you only work from tracking onwards).

The videos show other road users. Keep them private; blur faces and number plates in anything
published (screenshots in issues included).

Rides so far (all from a **hand-held phone**, so treat every number as provisional):

| Ride | `split` | Notes |
|---|---|---|
| 2026-11-12_1 | train | the detector v2 trained on 206 of its frames |
| 2026-11-20_1 | test | never used for training or tuning |

A mounted dash cam replaces the phone from late December 2026: calibration, rides and the
baseline will be redone with it.

## Pipeline
```
ingest -> track (YOLO11n + ByteTrack, 10 fps, frames <= 1280 px wide)
       -> clean_tracks -> geometry (zones, TTC, distance, corridor)
       -> rules (hand-written baseline)  and  events (labels)
       -> features -> risk (LightGBM, compared against the rule)
```
NOTES.md has the full record: results, debug log, decisions (section 11).

## Rules the code relies on
- **Classes**, fixed order: `0 car, 1 bus_truck, 2 two_wheeler, 3 auto_rickshaw, 4 person,
  5 animal, 6 other`. Map by **name** (`detect.class_map_for(model)`), never by number.
- **Mirror:** image-left = rider's RIGHT. Zones are thirds of the frame; CENTRE counts for both lights.
- **TTC** = 1 / slope of ln(box height) over the past 0.5 s within a track. Shrinking, steady
  or too-new tracks give `inf`.
- **Distance** `dist_m = k / (y2 - y_horizon)` from the box bottom (flat ground). Needs
  `data/calibration.json` from `calibrate.py`; until then `dist_m`, `lat_m`, `gap_m` are NaN
  and `in_corridor` is False.
- **Labels** (`events.py`): 1 if, within the next 2 s, the track
  A. is closer than its class danger distance and inside the corridor (needs calibration),
  B. passes alongside (last row big and at a side edge), or
  C. is too close to measure (big and at the bottom edge).
- **No leakage:** labels may look into the future; features may only use the past.
- **Split by ride**, never by frame. The test ride is scored once, at the end.

## Known gaps: good places to start
| Area | Question |
|---|---|
| Labels | The window [t, t + 2 s] includes the present. Does the model learn "event now" (big, cut-off boxes) instead of "event soon"? In the first model, `aspect` ranks 2nd and TTC ranks low. |
| Labels | Event B uses a track's last row. A tracker losing a vehicle mid-frame, or camera panning, creates fake B events. |
| Features | `ttc_1s = inf` means both "too new to measure" and "not closing". |
| Features | `age_s` ranks 1st. Real signal, or an artefact of how tracks end? |
| Validation | There is no val ride yet; `choose_threshold` needs one. |
| Detector | Domain shift from phone frames to dash cam frames is not measured yet. |
| Evaluation | `risk.evaluate` is not written: precision, recall, false alarms per minute, warning lead time. |
| Baseline | The rule's 32% precision comes from by-eye judging with `judge_alarms.py`, which is not in the repo yet. |
