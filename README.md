# Personalized Driver Behavior Monitoring and Early Risk Prediction using 3D-CNN and Cross-Attention Multi-Sensor Fusion

BTech Final Year Major Project (CSE), PVPIT, batch 2023-2027
Project Guide: Mrs. Urmila V. Patil

| Member | Roll No. | Workstream |
|---|---|---|
| Anuja Naik | 4036 | A. Vision pipeline |
| Tanishq Basagare | 4026 | B. Motion pipeline |
| Maruf Nadaf | 4031 | C. Fusion, personalization, forecasting |
| Gautam Iyengar | 4020 | D. Platform and delivery |

> Status: **Phase 1 complete (real data + feature code); Phase 2 (baselines) in progress.** `main` holds the last reviewed checkpoint; active work is on `dev`. Full log: `docs/PROGRESS.md`; plan: `docs/00_PROJECT_PLAN.md`.

---

## Progress

Phase status (gates defined in `docs/07_phase_task_breakdown.md`):

| Phase | Scope | Status |
|---|---|---|
| P0 Foundations | scaffold, CI, contracts, stub pipeline | ✅ complete (tag `v0.0`) |
| P1 Data & features | real UAH + DMD through the contract, feature extractors, splits, data report | ✅ code complete (own-data pilot still pending) |
| P2 Baselines | B1–B7, metrics library, training loop | 🔄 in progress |
| P3 Fusion | cross-attention, modality dropout, ablations | ⏳ fusion model not started (needs paired data); motion degradation simulators (P3-B1) and motion-only robustness curves (first part of P3-C4) ✅ done by Tanishq; inference / replay engine (P3-D1) ✅ done by Gautam |
| P4–P7 | personalization, forecasting, system, evaluation, report | ⏳ not started |

Baseline results so far — driver-disjoint (leave-one-driver-out), 3 seeds; see `experiments/results.csv` and `experiments/baselines/`. "Done by" is who actually built it; every baseline completed to date was built by Maruf. Not-yet-started baselines are to be assigned.

| Baseline | Data | Done by | Result (macro-F1) | Status |
|---|---|---|---|---|
| B1 rules | UAH | Maruf | 0.466 | ✅ |
| B2 sensor-only LSTM | UAH | Maruf | 0.660 | ✅ |
| B2 + long past context | UAH | Maruf | 0.800¹ | ✅ |
| LSTM-AE (normal-only) | UAH | Maruf | AUROC — negative result recorded | ✅ |
| B3 camera-only LSTM | DMD | Maruf | 0.680 raw / **0.706 relative** | ✅ |
| B4 / B5 video CNN, 3D-CNN | DMD clips | Anuja (A) | — | ⏳ go/no-go pending |
| B6 / B7 fusion baselines | paired | _to be assigned_ | — | ⏳ needs paired camera+IMU data |

¹ UAH labels are per-trip, which inflates the context gain; see `docs/PROGRESS.md`.

### Handover — next tasks (assigned 2026-12-20)

Maruf built everything up to the handover. Continuing work is split below.

| Member | Task | Branch | Status |
|---|---|---|---|
| Anuja (A) | Per-driver EAR calibration | `feat/a-ear-calibration` | ✅ done, merged 2026-12-27 |
| Anuja (A) | Camera degradation simulators | `feat/a-degrade-vision` | ⏳ assigned |
| Tanishq (B) | Motion degradation simulators | `feat/b-degrade-motion` | ✅ done, merged 2026-12-24 |
| Tanishq (B) | Robustness curves, motion-only model | `feat/b-robustness-curves` | ✅ done, merged 2026-12-25 |
| Tanishq (B) | Motion event thresholds | `feat/b-event-thresholds` | ⏳ assigned |
| Gautam (D) | Inference / replay engine | `feat/d-inference-replay` | ✅ done, merged 2026-12-27 |
| Gautam (D) | Replay engine fixes + live dashboard | `feat/d-live-dashboard` | ⏳ assigned |

**Each person works on their own branch off `dev`**, opens a pull request into `dev`, keeps `make test` green, and never commits anything under `data/` (datasets are git-ignored and licensed). Full task context: `docs/07_phase_task_breakdown.md`; git rules: `CONTRIBUTING.md`.

**Anuja — Vision (workstream A).** Branch `feat/a-ear-calibration` — ✅ **done, merged 2026-12-27**
- **Delivered (tasks P1-A2 / P4-A1):** `calibrate_driver_ear` in `src/driverisk/features/vision.py` estimates a driver's own eye-closed threshold from an unlabelled enrollment window and falls back to the global 0.15 when the data is unclear. Settings in `configs/vision.yaml`, script `scripts/evaluate_ear_calibration.py`, report `experiments/ear_calibration.md`.
- **Results (eye-closed F1, 16 drowsiness sessions, 13 drivers):** 0.946 → 0.957 with 20% enrollment, 0.947 → 0.957 with 30%, 0.942 → 0.945 with 50%; across sessions 0.934 → 0.931 (3 drivers). Most of the gain comes from one driver, gE/29.
- **Limits:** two settings were tuned on these same drivers. When enrollment also includes distraction sessions, the average per driver drops (section 8 of the report). No processing script uses the calibration yet, so the B3 results are unchanged.

**Anuja — Camera degradation (assigned 2026-12-27).** Branch `feat/a-degrade-vision`
- **Task (P3-A2):** write `src/driverisk/evaluation/degrade_vision.py`, the camera version of Tanishq's `degrade_motion.py`. Three functions: occlusion (a share of frames becomes face-not-found, random or in one continuous block), landmark jitter, and a low-light proxy (lower `face_conf` and random lost detections). See `docs/04_experiment_protocol.md` section 3.4.
- **Why:** the robustness study (A3) has only motion curves. The camera and fusion curves need these functions first.
- **How:** degrade the cached landmarks **before** feature extraction, so EAR, PERCLOS and head pose change the way they would with a bad camera. The exception is `face_conf`, which is computed during extraction and has to be lowered there or after it. Connect the functions to `scripts/process_dmd.py` as optional flags that are off by default, with a seed. Never change the input arrays, and always write degraded trips to a separate `--out` folder.
- **Done when:** unit tests cover each function (including same seed, same result, and level 0 changes nothing), trips made without the flags are identical to before, and `experiments/vision_degradation.md` shows how face-visible share and eye-closed F1 change at three or more levels of each degradation. The 16 drowsiness sessions are enough; no videos or model training are needed.

**Tanishq — Motion (workstream B).** Branch `feat/b-degrade-motion` — ✅ **done, merged 2026-12-24**
- **Delivered (task P3-B1):** `src/driverisk/evaluation/degrade_motion.py` with IMU axis rotation ("phone moved"), noise, and random or continuous sample loss. They run on the raw accelerometer before feature extraction, through `scripts/process_uah.py` (`--rotation-deg`, `--snr-db`, `--drop-fraction`), are off by default, and are covered by unit tests.
- **Using it:** always pass a separate `--out` folder for degraded trips. The default output is the clean `data/processed/uah`, which `--overwrite` would replace.

**Tanishq — Robustness curves.** Branch `feat/b-robustness-curves` — ✅ **done, merged 2026-12-25**
- **Delivered (first part of task P3-C4):** robustness curves for the motion-only model, B2, trained on clean trips and tested on degraded ones (6 leave-one-driver-out folds, seeds 0, 1, 2). Report, tables and plots: `experiments/ablations/A3.md`; script `scripts/run_robustness_uah.py`; levels in `configs/robustness_uah.yaml`.
- **Results (macro-F1, clean 0.657):** missing steps hurt most (0.455 at 25%, 0.247 at 50%); 50% sample loss gives 0.47–0.49; 0 dB noise 0.543, with no clear effect at 10 or 20 dB; a mid-trip phone rotation of 60° gives 0.592 (Y axis) to 0.629 (X and Z).
- **Still open:** curves for the camera and fusion models. The fusion models do not exist yet, so A3 stays open until they do.

**Tanishq — Motion event thresholds (assigned 2026-12-27).** Branch `feat/b-event-thresholds`
- **Task (P1-B3):** tune the limits in `configs/events.yaml` for harsh braking, harsh acceleration and sharp turns against the events UAH logged itself. `lane_weave` stays as it is, because UAH's inertial events do not cover it.
- **Why:** the current limits are guesses. On the 40 UAH trips (above 50 km/h, matched within ±1 s) the detector in `src/driverisk/features/events.py` finds 14 of the 647 logged events: braking 11 of 275, acceleration 0 of 175, turns 3 of 197. Most logged events (571) are level 1, the lowest, so part of the task is deciding which levels count as harsh.
- **How:** write a script (for example `scripts/evaluate_events_uah.py`) that reports found, missed and extra events per type and UAH level, only where speed is above 50 km/h (UAH does not log events below that). Run it with the current limits first. Then choose limits per event type on five drivers and test on the sixth, for all six drivers.
- **Done when:** before and after results are in `experiments/event_thresholds.md`, the chosen limits are in `configs/events.yaml` and still marked as proposed (the guide must approve them before they are frozen), aggressive trips still have more events per hour than normal ones, and there are unit tests.

**Gautam — Platform & delivery (workstream D).** Branch `feat/d-inference-replay` — ✅ **done, merged 2026-12-27**
- **Delivered (task P3-D1):** the inference / replay engine in `src/driverisk/inference/`. It slides the contract's 5-second window along a processed trip, runs a predictor on each window, and sends status, alert, degraded and recovered messages at real-time or faster speed. It loads a `CrossAttentionFusion` checkpoint from `models/` if there is one and otherwise uses a simple stub predictor.
- **Using it:** `uv run python scripts/replay_trip.py <trip.parquet> --speed 10` (`--speed inf` for no waiting, `--alerts-only` for alerts only).
- **Checked on real data:** all 105 processed trips (40 UAH, 65 DMD) replay to the end, every message is valid against `serving/schemas.py`, and the windows are identical to those of `WindowDataset`.
- **Limits:** the alerts come from the stub, not a trained model, so they are not accurate (it calls 3,001 of 4,699 normal DMD windows distracted). It can raise an alert every second, because limiting repeated alerts is a later task (P4-C4). The dashboard still shows the scripted demo.

**Gautam — Replay engine fixes + live dashboard (assigned 2026-12-27).** Branch `feat/d-live-dashboard`
- **Part 1, three fixes in `src/driverisk/inference/`, each with a test:**
  1. `load_predictor()` crashes when the file it finds in `models/` is damaged or belongs to another model (for example a B2/B3 checkpoint). When it found the file by itself, log a warning and use the stub. When the user passed `--checkpoint`, stop with a clear error.
  2. A trained model needs the normalization values from its training. Save `NormStats` inside the checkpoint, load and use them automatically, and warn when they are missing. The stub must keep getting values that are not normalized.
  3. Set an alert's `degraded` to true when the camera or motion data is missing in any part of the window, not only in all of it (`docs/05_api_contract.md` section 3.4).
- **Part 2, live dashboard (task P3-D2):** connect `ReplayEngine.replay_async` to the WebSocket `/v1/trips/{trip_id}/stream`, so that `POST /v1/replay` plays the requested processed trip at the requested speed, and let the user start such a replay from `dashboard/index.html`.
- **Rules:** keep the scripted demo as it is, because it must work without any data. Accept only the ids of trips that exist in `data/processed/`, never a file path from the request, and answer an unknown id with a clear 404. If `serving/schemas.py` or an endpoint changes, update `docs/05_api_contract.md` and the OpenAPI snapshot in the same PR.
- **Done when:** a real processed trip plays live on the dashboard, the page says that the alerts come from the stub, the scripted demo still works, and tests cover the replay stream (on a small fixture trip) and the unknown-id case.

Fusion / personalization / forecasting (workstream C) is currently unassigned; see `docs/07_phase_task_breakdown.md`.

Current data: UAH-DriveSet 40 routes (loaders validated); DMD 14 drivers / 65 sessions (distraction + drowsiness), MediaPipe features cached, 13/14 drivers have drowsy labels; **own recordings not yet collected** (the blocker for real multi-sensor fusion).

Next: close P2 (3D-CNN go/no-go ADR, holdout-vs-LODO decision), then cross-attention fusion (P3). Detailed roadmap and honest limits in `docs/PROGRESS.md`.

---

## What this project does

A driver-monitoring system that fuses in-cabin camera video with smartphone IMU and GPS data to detect abnormal driving (aggressive acceleration, sudden braking, lane weaving, micro-sleep, distraction), learn each driver's own "normal", and warn seconds before behavior becomes dangerous.

## Three innovation pillars

1. **Cross-attention fusion** that stays reliable when one sensor degrades or fails (trained with modality dropout, compared against simple concatenation).
2. **Personalized per-driver baseline**: alerts are based on deviation from the driver's own normal, not one fixed global threshold.
3. **Predictive risk engine** with **explainable alerts**: warns ahead of time and says why.

## Pipeline at a glance

```mermaid
flowchart LR
    A[Camera frames] --> B[Vision features<br/>MediaPipe / 3D-CNN]
    C[IMU + GPS] --> D[Motion features]
    B --> E[Cross-attention fusion]
    D --> E
    E --> F[Stage 1: LSTM-AE<br/>learns normal]
    E --> G[Stage 2: classifier]
    F --> H[Personal baseline]
    G --> I[Stage 3: risk forecaster]
    H --> I
    I --> J[Explainable alerts<br/>FastAPI dashboard]
```

Details: `docs/02_architecture.md`.

## Repository layout

See `docs/00_PROJECT_PLAN.md` section 2 for the full tree. Top level:

```
configs/   data/   dashboard/   docs/   experiments/   notebooks/
scripts/   src/driverisk/   tests/
```

## Documentation index

| Doc | Purpose |
|---|---|
| `docs/00_PROJECT_PLAN.md` | Structure, phases, priorities, team split |
| `docs/01_literature_notes.md` | The 11 references and how each supports the project |
| `docs/02_architecture.md` | Modules, data flow, models, edge vs server |
| `docs/03_data_contract.md` | Frozen feature schema, shapes, labels (read before coding) |
| `docs/04_experiment_protocol.md` | Splits, metrics, ablations |
| `docs/05_api_contract.md` | FastAPI endpoints and alert JSON |
| `docs/06_data_collection_protocol.md` | How we record our own trips, consent and safety |
| `docs/07_phase_task_breakdown.md` | Per-phase, per-person task list |
| `docs/08_team_workflow.md` | Roles, rituals, definition of done |
| `docs/09_risk_register.md` | Risks and mitigations |
| `docs/10_glossary.md` | Terms and abbreviations |
| `docs/decisions/` | Architecture decision records (ADRs) |
| `docs/reports/README.md` | Outlines for synopsis, mid-term and final report |
| `CONTRIBUTING.md` | Git workflow, code style, PR rules |

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 and the exact environment from `uv.lock`).

```bash
git clone https://github.com/MarufxAlchemist/Driver-risk-fusion.git && cd Driver-risk-fusion
make setup          # create env, install deps, pre-commit hooks
make test           # unit, contract and integration tests on stub data
make demo-stub      # stub data -> validator -> toy fusion -> mock API
make serve          # mock API at http://127.0.0.1:8000 (dashboard at /dashboard/)
```

On Windows without `make`, use `.\make.ps1 <target>` (same targets).

## Datasets

UAH-DriveSet, DMD (Driver Monitoring Dataset) and our own recordings. Data is never committed to git. See `data/README.md` for download steps and current dataset status.

## License

MIT for our code (see `LICENSE`; to be confirmed with the guide, ADR-0001). Dataset licenses are separate and must be respected.
