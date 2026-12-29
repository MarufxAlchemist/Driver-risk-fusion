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
| P3 Fusion | cross-attention, modality dropout, ablations | ⏳ fusion model not started (needs paired data); motion degradation simulators (P3-B1) and motion-only robustness curves (first part of P3-C4) ✅ done by Tanishq; camera degradation simulators (P3-A2) ✅ done by Anuja; inference / replay engine (P3-D1) ✅ done by Gautam |
| P4 Personalization & prediction | per-driver baseline, risk forecaster, explanations | ⏳ per-driver EAR calibration (P4-A1) ✅ done by Anuja; personal motion baseline (P4-C1) assigned to Tanishq; the rest not started |
| P5–P7 | system, evaluation, report | ⏳ not started |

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
| Anuja (A) | Camera degradation simulators | `feat/a-degrade-vision` | ✅ done, merged 2026-12-29 |
| Anuja (A) | Robustness curves, camera-only model | `feat/a-robustness-curves` | ⏳ assigned |
| Tanishq (B) | Motion degradation simulators | `feat/b-degrade-motion` | ✅ done, merged 2026-12-24 |
| Tanishq (B) | Robustness curves, motion-only model | `feat/b-robustness-curves` | ✅ done, merged 2026-12-25 |
| Tanishq (B) | Motion event thresholds | `feat/b-event-thresholds` | ✅ done, merged 2026-12-29; limits need guide approval |
| Tanishq (B) | Personal driver baseline | `feat/b-personal-baseline` | ⏳ assigned |
| Gautam (D) | Inference / replay engine | `feat/d-inference-replay` | ✅ done, merged 2026-12-27 |
| Gautam (D) | Replay engine fixes | `fix/d-replay-engine-fixes` | ✅ done, merged 2026-12-29 |
| Gautam (D) | Live dashboard | `feat/d-live-dashboard` | ⏳ assigned |

**Each person works on their own branch off `dev`**, opens a pull request into `dev`, keeps `make test` green, and never commits anything under `data/` (datasets are git-ignored and licensed). Full task context: `docs/07_phase_task_breakdown.md`; git rules: `CONTRIBUTING.md`.

**Anuja — Vision (workstream A).** Branch `feat/a-ear-calibration` — ✅ **done, merged 2026-12-27**
- **Delivered (tasks P1-A2 / P4-A1):** `calibrate_driver_ear` in `src/driverisk/features/vision.py` estimates a driver's own eye-closed threshold from an unlabelled enrollment window and falls back to the global 0.15 when the data is unclear. Settings in `configs/vision.yaml`, script `scripts/evaluate_ear_calibration.py`, report `experiments/ear_calibration.md`.
- **Results (eye-closed F1, 16 drowsiness sessions, 13 drivers):** 0.946 → 0.957 with 20% enrollment, 0.947 → 0.957 with 30%, 0.942 → 0.945 with 50%; across sessions 0.934 → 0.931 (3 drivers). Most of the gain comes from one driver, gE/29.
- **Limits:** two settings were tuned on these same drivers. When enrollment also includes distraction sessions, the average per driver drops (section 8 of the report). No processing script uses the calibration yet, so the B3 results are unchanged.

**Anuja — Camera degradation.** Branch `feat/a-degrade-vision` — ✅ **done, merged 2026-12-29**
- **Delivered (task P3-A2):** `src/driverisk/evaluation/degrade_vision.py` with face occlusion (random frames or one continuous block), landmark jitter and a low-light proxy. They run on the cached landmarks through `scripts/process_dmd.py` (`--occlusion-fraction`, `--occlusion-contiguous`, `--jitter-sigma`, `--low-light-drop`, `--low-light-conf-scale`, `--seed`), are off by default, and need a separate `--out` folder.
- **Results (eye-closed F1, clean 0.939, mean of seeds 0, 1, 2):** a continuous block hurts most (0.810 at 25%, 0.589 at 50%); random loss of 50% of the frames gives 0.871; jitter of 0.002 gives 0.841; severe low light gives 0.924, but there `mask_v` is false for every step. Report `experiments/vision_degradation.md`, script `scripts/evaluate_vision_degradation.py`.
- **Limits:** jitter does not change head pose, which comes from a separate transform. Jitter of 0.005 or more removes almost all eye-closed detections.

**Anuja — Camera robustness curves (assigned 2026-12-29).** Branch `feat/a-robustness-curves`
- **Task (camera part of P3-C4, ablation A3):** measure how the camera-only model B3 gets worse when the camera is bad. It is the camera version of Tanishq's `scripts/run_robustness_uah.py`: train on clean trips, test on degraded ones.
- **Why:** A3 has curves for the motion-only model only. The fusion model must later be compared with both single-sensor models.
- **How:** write `scripts/run_robustness_dmd.py` and `configs/robustness_dmd.yaml`. Use B3 with the raw features, the 14 leave-one-driver-out folds of `splits_both.json`, and seeds 0, 1, 2. For each fold, reuse the setting listed as "chosen" in `experiments/baselines/b3_dmd.md` instead of tuning again; that leaves 42 trainings. Save the trained weights under `data/` so that an interrupted run can continue. Normalize the degraded test trips with the statistics of the **clean training** trips.
- **Levels:** missing camera steps (0, 10, 25, 50, 100%, with `robustness_curve(..., modality="camera")`) and the 12 degraded trip sets of the data package: random and continuous occlusion (10, 25, 50%), jitter (0.0005, 0.001, 0.002) and low light (mild, medium, severe).
- **Data:** all 65 processed DMD trips, the 12 degraded sets and `splits_both.json`, shared privately by Maruf. No videos or landmark files are needed.
- **Done when:** the clean result is close to the known B3 score (macro-F1 0.680), macro-F1 (mean ± std over seeds) is reported for every level, a camera section with plots is added to `experiments/ablations/A3.md` without changing the motion results, results are saved as `A3_camera_results.csv` and `A3_camera_summary.csv`, and unit tests cover the new code on small made-up data. The report must say that the degraded sets use one degradation seed, and that at the severe low-light level the model gets no camera data at all, because every step is masked.

**Tanishq — Motion (workstream B).** Branch `feat/b-degrade-motion` — ✅ **done, merged 2026-12-24**
- **Delivered (task P3-B1):** `src/driverisk/evaluation/degrade_motion.py` with IMU axis rotation ("phone moved"), noise, and random or continuous sample loss. They run on the raw accelerometer before feature extraction, through `scripts/process_uah.py` (`--rotation-deg`, `--snr-db`, `--drop-fraction`), are off by default, and are covered by unit tests.
- **Using it:** always pass a separate `--out` folder for degraded trips. The default output is the clean `data/processed/uah`, which `--overwrite` would replace.

**Tanishq — Robustness curves.** Branch `feat/b-robustness-curves` — ✅ **done, merged 2026-12-25**
- **Delivered (first part of task P3-C4):** robustness curves for the motion-only model, B2, trained on clean trips and tested on degraded ones (6 leave-one-driver-out folds, seeds 0, 1, 2). Report, tables and plots: `experiments/ablations/A3.md`; script `scripts/run_robustness_uah.py`; levels in `configs/robustness_uah.yaml`.
- **Results (macro-F1, clean 0.657):** missing steps hurt most (0.455 at 25%, 0.247 at 50%); 50% sample loss gives 0.47–0.49; 0 dB noise 0.543, with no clear effect at 10 or 20 dB; a mid-trip phone rotation of 60° gives 0.592 (Y axis) to 0.629 (X and Z).
- **Still open:** curves for the camera model (assigned to Anuja, see above) and the fusion models. The fusion models do not exist yet, so A3 stays open until they do.

**Tanishq — Motion event thresholds.** Branch `feat/b-event-thresholds` — ✅ **done, merged 2026-12-29**
- **Delivered (task P1-B3):** `scripts/evaluate_events_uah.py` compares the motion event detector with the events UAH logged itself (at 50 km/h or more, one-to-one matches within ±1 s) and chooses each limit on five drivers, testing on the sixth. The new limits are in `configs/events.yaml`, the old ones in `configs/events_original.yaml`, and the report is `experiments/event_thresholds.md`.
- **Results (F1, old limits → new limits, all 40 trips):** harsh braking 0.056 → 0.685 (limit −3.0 → −1.2 m/s²), harsh acceleration 0.000 → 0.470 (2.5 → 0.8), sharp turns 0.000 → 0.305 (2.5 → 1.0). Tested on drivers not used for choosing the limit: 0.685, 0.441 and 0.305. Aggressive trips have more detected events per hour than normal ones for all three types.
- **Limits:** the new values are **proposed until the guide approves them**. Acceleration and sharp turns still give many extra detections (128 and 297). Most logged events are level 1, the lowest; with levels 2 and 3 only, braking reaches 0.538 and sharp turns 0.057, and there are too few acceleration events to judge. The guide should also decide whether level 1 counts as harsh.

**Tanishq — Personal driver baseline (assigned 2026-12-29).** Branch `feat/b-personal-baseline`
- **Task (P4-C1, and a first UAH version of P4-C2 / ablation A4):** learn how each driver normally drives, and score new driving against that instead of one limit for everyone.
- **Why:** it is one of the three innovation pillars and `src/driverisk/personalization/` is still empty. The motion autoencoder shows the need: on driver d01, drowsy trips score *lower* than normal ones (AUROC 0.33), so no single limit can work for that driver.
- **Module:** follow `docs/02_architecture.md` section 4.6. Keep each driver's mean and spread of the score, pull both towards the global values when there are few windows (`n0` = 20), and update slowly after calibration, but never while an alert is active. Put the settings in `configs/personalization.yaml`.
- **Evaluation:** use the ready-made `personalization` part of `uah_splits.json`: the first two normal trips calibrate, later trips test. Take the error of the autoencoder (`train_autoencoder` and `score_windows` in `src/driverisk/training/autoencoder.py`) trained on the **other** drivers, seeds 0, 1, 2, and run the simple score `max_abs_acc` next to it, because the autoencoder was no better than it. Compare global and personal scoring by false alarms per hour at the same detection rate, per driver and on average.
- **Watch out:** d06 has no normal test trip, so report its false alarms as "not enough data", although the split file says `ok`. For d01 and d04 both calibration trips are on secondary roads and the normal test trip is on a motorway, so a difference there may come from the road, not the driver; say so in the report.
- **Expect a small or negative result:** in a rough pilot, personal scoring changed the share of normal windows flagged at 70% detection from 53% to 51% with one simple score and from 56% to 59% with another. Report what you find; the full test needs our own recordings.
- **Done when:** unit tests on made-up drivers cover little data, shrinkage, the slow update and the freeze during alerts; `experiments/ablations/A4.md` has the per-driver table and the limits above; `make lint` and `make test` pass.

**Gautam — Platform & delivery (workstream D).** Branch `feat/d-inference-replay` — ✅ **done, merged 2026-12-27**
- **Delivered (task P3-D1):** the inference / replay engine in `src/driverisk/inference/`. It slides the contract's 5-second window along a processed trip, runs a predictor on each window, and sends status, alert, degraded and recovered messages at real-time or faster speed. It loads a `CrossAttentionFusion` checkpoint from `models/` if there is one and otherwise uses a simple stub predictor.
- **Using it:** `uv run python scripts/replay_trip.py <trip.parquet> --speed 10` (`--speed inf` for no waiting, `--alerts-only` for alerts only).
- **Checked on real data:** all 105 processed trips (40 UAH, 65 DMD) replay to the end, every message is valid against `serving/schemas.py`, and the windows are identical to those of `WindowDataset`.
- **Limits:** the alerts come from the stub, not a trained model, so they are not accurate (it calls 3,001 of 4,699 normal DMD windows distracted). It can raise an alert every second, because limiting repeated alerts is a later task (P4-C4). The dashboard still shows the scripted demo.

**Gautam — Replay engine fixes.** Branch `fix/d-replay-engine-fixes` — ✅ **done, merged 2026-12-29**
- **Delivered:** a damaged or wrong checkpoint found in `models/` now logs a warning and the stub is used, while a bad `--checkpoint` stops with a clear error; `save_checkpoint()` stores the training `NormStats` with the model and they are applied automatically; an alert's `degraded` is true when either sensor is missing in any part of the window.

**Gautam — Live dashboard (assigned 2026-12-27).** Branch `feat/d-live-dashboard`
- **Small leftover fix:** a few damaged files still crash `load_predictor()` (for example a file containing only `junk`). Catch every `Exception` while reading the file and building the model, raise `CheckpointLoadError`, and add a test.
- **Task (P3-D2):** connect `ReplayEngine.replay_async` to the WebSocket `/v1/trips/{trip_id}/stream`, so that `POST /v1/replay` plays the requested processed trip at the requested speed, and let the user start such a replay from `dashboard/index.html`.
- **Rules:** keep the scripted demo as it is, because it must work without any data. Accept only the ids of trips that exist in `data/processed/`, never a file path from the request, and answer an unknown id with a clear 404. If `serving/schemas.py` or an endpoint changes, update `docs/05_api_contract.md` and the OpenAPI snapshot in the same PR.
- **Done when:** a real processed trip plays live on the dashboard, the page says that the alerts come from the stub, the scripted demo still works, and tests cover the replay stream (on a small fixture trip) and the unknown-id case.

Fusion and forecasting (the rest of workstream C) are currently unassigned; see `docs/07_phase_task_breakdown.md`.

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
