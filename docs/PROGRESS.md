# Progress log

Running log for the solo build (master prompt section 3.1). Newest entries on top within each section. Numbers are from commands run in this repo; nothing is estimated unless it says so.

---

## P2 work log (2026-12-18): DMD drowsiness sessions added, B3 re-run (drowsy now learnable)

Branch `feat/a-dmd-drowsiness`. The DMD drowsiness recordings were downloaded and extracted selectively (RGB face video + annotation JSON only, body/hands/mosaic skipped to save disk). Commit `868a26e+dirty` (the dirty flag is the regenerated data report and manifest split columns; data is git-ignored, the split is pinned by its sha256, as in earlier `+dirty` runs).

**Data.** The new drowsiness sessions ran through MediaPipe with the existing pipeline (`scripts/process_dmd.py --overwrite`): **65 DMD sessions, 14 drivers, 0 validator errors**, face found in 99–100% of frames on the new drowsiness trips. DMD now covers 4.24 h. Combined with UAH: **105 trips, 20 drivers** in `experiments/data_report.md`.
- **Unknown-label check first (as `configs/label_map_dmd.yaml` asks for new subjects): clean.** All 65 sessions (16 drowsiness) parsed with every label covered by the map and no malformed actions.
- **Drowsy coverage is the whole point: 13 of 14 DMD drivers now have drowsy (was 3).** Drowsy windows grew train 46→316, val 21→44, and **test 0→122 per seed** — drowsy is now actually in the held-out test folds instead of absent from 11 of them.
- `splits_both.json` remade from both manifests (`--write-manifests`): **20 drivers, 14 DMD leave-one-driver-out folds** (sha256 `300aa662375b`). UAH split unchanged (0 rows).

**B3 (camera-only LSTM, 16 vision features), leave-one-driver-out, 14 folds each training on 12 drivers.** 4 settings fixed beforehand, the validation driver picks setting and epoch, 3 seeds. No weight tuning and no test-set peeking: the only change from the 2026-12-16 run is the added drowsy coverage.

| Model (mean over folds, ± std over seeds) | val macro-F1 | test macro-F1 | balanced acc | drowsy F1 | reference (always distracted) |
|---|---|---|---|---|---|
| B3 raw, 14 drivers (2026-12-16, 3-driver drowsy) | 0.541 | 0.500 ± 0.011 | 0.506 | ≈0.06 | 0.245 |
| B3 raw, 14 drivers (13-driver drowsy) | — | **0.680 ± 0.001** | 0.720 ± 0.009 | 0.631 | 0.245 |
| B3 relative, 14 drivers (13-driver drowsy) | — | **0.706 ± 0.003** | 0.736 ± 0.005 | 0.640 | 0.245 |

- **The coverage fix did exactly what the 2026-12-16 note predicted.** Macro-F1 rises 0.500→0.680 (raw) and 0.528→0.706 (relative), driven almost entirely by **drowsy going from essentially unlearned (F1 ≈ 0.06) to F1 ≈ 0.63–0.64** (relative recall 0.715, precision 0.648). This is a coverage effect, not tuning: with drowsy present in the training drivers of every fold the class is now learnable, whereas before 11 of 14 folds had no drowsy to test on.
- **Relative features still win, and by a clear margin** (test 0.706 vs 0.680, +0.026, >1 seed-std; higher per class on all three). This holds the 2026-12-16 direction. Relative's confusion matrix is cleaner (fewer normal↔distracted swaps).
- **Per-action recognition (relative):** texting_right 0.95, texting_left 0.85, phonecall_right 0.76, hair_and_makeup 0.75, drinking 0.74, phonecall_left 0.73, reach_side 0.71. Weakest still talking_to_passenger 0.47 (cognitive/borderline) and radio 0.61.
- **Fold spread is wide** (test 0.42 for d28 to 0.85 for d36), expected with only 12 training drivers per fold. Both raw and relative agree d28 is the hardest held-out driver. Camera-only is a usable baseline well above the one-class reference; it is still **not** a standalone product model.
- Full tables (per-fold, candidate selection, confusion, per-action): `experiments/baselines/b3_dmd.md`, `experiments/baselines/b3rel_dmd.md`. New run rows in `experiments/results.csv`.

No library code or tests changed — this branch is data, config outputs and results only. (Ruff reports 3 findings + 1 format in `docs/human_tasks/colab_train.ipynb`; these are pre-existing on dev, not from this branch, and left untouched here.)

Still open (unchanged): the DMD class mapping is a proposal for the guide; the holdout-vs-LODO choice (B3 stays LODO per the 2026-12-16 decision).

---

## P2 work log (2026-12-16): 11 more DMD subjects, B3 re-run on 14 drivers

Branch `feat/a-dmd-more-drivers`. The other 11 DMD distraction subjects were downloaded and extracted (gB/7, gB/9, gB/10, gC/13, gC/14, gE/28, gE/29, gF/23, gZ/33, gZ/36, gZ/37; gE/28 has 2 recordings). Commit `870e7f0+dirty` (the dirty flag is the regenerated data report and manifest split columns; the data itself is git-ignored and the split is pinned by its sha256, as in earlier `+dirty` runs).

**Data.** 40 new sessions ran through MediaPipe and were processed with the existing pipeline (`scripts/process_dmd.py --overwrite`): **52 DMD trips in total, 14 drivers, 0 validator errors**, face found in 85–100% of frames (lowest 85% on d28/s2). DMD now covers 3.57 h (was 0.78 h over 3 drivers). All new sessions are distraction; drowsy still comes only from the original three drivers' `s5` sessions.
- **Unknown-label check first (as `configs/label_map_dmd.yaml` asks for new subjects): clean.** All 52 annotations parsed with no label outside the map and no malformed actions. The class mapping is still the proposal for the guide; only the label *names* are confirmed on the new subjects now.
- `splits_both.json` remade from both manifests (`--write-manifests`): **20 drivers, 14 DMD leave-one-driver-out folds**. The UAH split did not change (0 rows). `experiments/data_report.md` regenerated (new sha256 `a4b3b3c12239`).
- **Holdout decision (Maruf, 2026-12-16): B3 stays leave-one-driver-out.** With 14 subjects the 70/15/15 holdout of `docs/04` §2 is now viable (DMD would be 10/2/2), and `configs/splits.yaml` still carries that note; switching B3 to holdout is left as a **separate decision**, not done here.

**B3 (camera-only LSTM, 16 vision features), leave-one-driver-out, now 14 folds each training on 12 drivers** (was 3 folds training on *one* driver). 4 settings fixed beforehand, the validation driver picks setting and epoch, 3 seeds. ~1.8 h (raw) + ~1.5 h (relative) on the laptop CPU.

| Model (mean over folds, ± std over seeds) | val macro-F1 | test macro-F1 | balanced acc | reference (always distracted) |
|---|---|---|---|---|
| B3 raw, **3 drivers** (2026-12-15) | 0.489 | 0.319 ± 0.025 | 0.484 | 0.245 |
| B3 raw, **14 drivers** | 0.541 | **0.500 ± 0.011** | 0.506 | 0.250 |
| B3 relative, **14 drivers** | 0.573 | **0.528 ± 0.018** | 0.540 | 0.250 |

- **The extra drivers fixed what the 2026-12-15 note said they would.** B3 rises from 0.319 to 0.500 macro-F1, seed variance halves (±0.011 vs ±0.025), and **every fold now beats the one-class reference** (per-fold test 0.385 for d10 to 0.624 for d06; before, fold 0 was below chance on validation). The per-person/per-camera offset that one training driver could not average out is now averaged over twelve.
- **Relative features (causal per-trip median subtraction) now help, and validation agrees** (val 0.573 vs 0.541; test 0.528 vs 0.500, higher in 12 of 14 folds). This **reverses** the 2026-12-15 result, where validation preferred raw and the test gain was one driver only. The gain (+0.028 test) is modest and about one seed-std, so: a real but small improvement, not a headline. d05 is noisy under relative (one seed 0.767, two near 0.49).
- **Phone calls are recognised after all** — the 2026-12-15 doubt is partly overturned. By the action filling each window: texting_right 0.98, texting_left 0.83, phonecall_left 0.75, hair_and_makeup 0.76, drinking 0.74, reach_side 0.74, phonecall_right 0.70. Weakest: talking_to_passenger 0.30 (borderline/cognitive, as flagged) and radio 0.59.
- **Drowsy is still essentially unlearned (F1 ≈ 0.06–0.10).** It is a coverage limit, not a model failure: drowsy windows exist only for d01/d05/d06, so 11 of the 14 leave-one-out test folds have zero drowsy. The main confusion is normal↔distracted. Camera-only is a usable baseline above the reference now, still **not** a standalone product model.
- Full tables (per-fold, candidate selection, confusion, per-action recognition): `experiments/baselines/b3_dmd.md`, `experiments/baselines/b3rel_dmd.md`. Six run rows in `experiments/results.csv`.

Still open (unchanged): `docs/03` §3.2 still says the distraction set is not downloaded; the DMD class mapping is a proposal for the guide; the holdout-vs-LODO choice above.

Lint clean; full suite green (471 tests, `pytest -m "not slow"` exit 0; the MediaPipe-model tests stay skipped, this work tree has no model file). No library code or tests changed — this branch is data, configs' outputs and results only.

---

## P2 work log (2026-12-15, later): B2 with more past context (clear gain)

Branch `feat/b-b2-context`. Regularization did not help B2 (entry below), but B2 scores 0.66 per 5 s window and 0.89 when a whole trip votes. So: does more past context help? Nine candidates `w+s` fixed before the run (window of w seconds, class probabilities averaged over the last s seconds), all causal and using at most 60 s of the past. Same network, training, 6 leave-one-driver-out folds and 3 seeds; the validation driver chooses. Every candidate is scored at the same decision times (from 60 s into each trip), so B2 itself is 0.674 here, not 0.660. 56 min on CPU, commit `3706140`.

| Test drivers (mean over folds, ± std over seeds) | macro-F1 | balanced acc | ECE | trip acc |
|---|---|---|---|---|
| B2 (`5+1`) | 0.674 ± 0.004 | 0.681 ± 0.004 | 0.095 ± 0.003 | 0.917 ± 0.036 |
| B2 with chosen context | **0.800 ± 0.009** | 0.801 ± 0.009 | 0.116 ± 0.008 | 0.925 ± 0.029 |

- **+0.126 macro-F1, positive in all 6 folds and all 3 seeds** (+0.06 to +0.22). F1 rises for normal (0.71 -> 0.83), aggressive (0.64 -> 0.74) and drowsy (0.68 -> 0.83).
- Averaging alone gives most of it: on validation `5+55` (0.824) equals `15+45` (0.824) and `30+30` (0.820). The simplest version is the original B2 with its outputs averaged over 55 s, with no retraining.

Limits, to state wherever this number is used:
- **UAH labels are per trip**, so the true class never changes inside a trip and averaging can only help. Real drivers change state within a trip; this gain will be smaller there and is untested.
- It reacts slowly: with 60 s of context a change of style shows up after tens of seconds. It suits a slowly changing driver-state score, **not** sudden events or early warning, which need the 5 s window.
- Every fold chose a candidate that uses the full 60 s, so the limit, not the data, set the amount of context.
- Trip accuracy does not change beyond noise, and calibration (ECE) gets slightly worse.
- The idea came from B2's trip accuracy on the test drivers, so the test drivers were not completely untouched by the design; the choice among candidates used validation only.
- The 5 s window of the data contract is unchanged.

Tests **471 passed**, lint clean. Full table: `experiments/baselines/b2_context_uah.md`.

---

## P2 work log (2026-12-15): B2 regularization study (no gain)

Branch `feat/b-b2-tuning`. Question: B2 overfits the training drivers (epoch 0-1 in 8 of 18 trainings); do augmentation, dropout, a smaller network, weight decay or a lower learning rate help? Six settings fixed on 2026-12-07 before any run (`configs/baselines_uah.yaml`, `b2_tuning`). In each of the 6 folds the validation driver chooses the setting; only the chosen one is scored on the test driver (108 trainings, 96 min on the laptop CPU, commit `de36961`).

| | test macro-F1 | trip accuracy |
|---|---|---|
| B2 as first run (2026-12-04) | 0.660 ± 0.003 | 0.894 ± 0.036 |
| B2, setting chosen per fold | 0.657 ± 0.004 | 0.905 ± 0.041 |

- **No improvement.** The six settings lie within 0.005 of each other on validation (means 0.667-0.672), the unchanged one is the highest, and the choice differs from fold to fold (`base` 2x, `aug_reg` 2x, `slow` 2x). The trip-accuracy difference is below one standard deviation.
- So regularization is not what limits B2. The original B2 settings stay the reference baseline (0.660).
- The study was interrupted twice on 2026-12-07 without a result file (fold 0 had finished; this run gave the same numbers for it). The script now saves every finished training and fold and resumes (`scripts/tune_b2_uah.py`); model weights are deleted after each fold.

Tests **461 passed**, lint clean. Full table: `experiments/baselines/b2_tuned_uah.md`.

---

## P1/P2 work log (2026-12-15): DMD distraction data, B3 camera-only on DMD (P2-A1)

Branches `feat/a-dmd-distraction`, `feat/a-b3-camera`.

**Data.** The DMD distraction files of the same three people (gA/1, gA/5, gB/6; sessions s1, s2, s3) were extracted and processed: 9 new trips, 12 DMD trips in total, 0 validator errors, face found in 95.9-100% of frames. DMD now has `normal` (from `safe_drive`) and `distracted`. Still only 3 drivers. The trip numbers of the drowsiness sessions moved from `_01` to `_02` (session order within a day). `experiments/data_report.md` regenerated; the UAH rows did not change.

**Checks on the real files.**
- Label names: all labels are in the map. Six were missing and were added as ignored (`hands_using_wheel/*`, `hand_on_gear`, `talking`). `standstill_or_waiting` was never seen. The class mapping itself is **still a proposal for the guide**.
- Timing: annotation frames run over the face video (same frame count, within 1). Head movement against `not_looking_road` agrees best at 0.1 s in the sessions with enough off-road gaze, so no frame shift is applied.
- **Head-pose signs confirmed** (open since P1): relative to safe driving, yaw is -16 deg when texting left, +16 deg texting right and +42 deg towards the passenger; pitch falls in both texting cases. So yaw + = driver's right and pitch + = up, as contract 4.1 says. Now a real-data test.

**B3.** The B2 network on the 16 vision features, leave-one-driver-out over 3 drivers (**each fold trains on one driver**), 4 settings fixed beforehand, the validation driver picks setting and epoch, 3 seeds.

| Model (mean over folds, ± std over seeds) | val macro-F1 | test macro-F1 | balanced acc |
|---|---|---|---|
| always `distracted` (reference) | | 0.245 | 0.333 |
| B3, raw features | 0.489 | 0.319 ± 0.025 | 0.484 ± 0.014 |
| B3, relative features | 0.471 | 0.417 ± 0.049 | 0.536 ± 0.035 |

- **B3 is weak and not a usable camera model.** In fold 0 its validation score is 0.03-0.12, below the one-class reference: features carry a per-person, per-camera offset (median head pitch while looking at the road: +9 to +18 deg for d01 and d05, about -1 to -3 deg for d06), and one training driver teaches the model that offset.
- The second run subtracts each trip's running median so far (`data/relative.py`; causal, no labels). It was added **after** the first run's results were seen. Test macro-F1 rises by 0.10, but nearly all of it is driver d06 (0.41 -> 0.68); d05 falls (0.33 -> 0.29), and **validation does not prefer it** (0.471 vs 0.489). So this is not claimed as an improvement; it is a hypothesis to test again with more drivers.
- Phone calls (about a quarter of the labelled windows) hardly move the head or eyes. Face features alone may not be enough for them.
- `drowsy` has only 67 labelled windows, all from session s5, which has no `normal` label, so a session effect cannot be excluded.
- No further tuning was done: with one training driver per fold it would fit noise. **More DMD subjects are what this needs**; they also allow the 70/15/15 split of `04` section 2.

**Needs Maruf's decision** (not changed): `docs/03` section 3.2 still says the distraction set is not downloaded and lists no distraction labels; `docs/04` section 2 gives DMD a 70/15/15 split, while `configs/splits.yaml` now adds leave-one-driver-out folds for DMD until there are more subjects.

Tests **465 passed**, 3 skipped (they need the downloaded MediaPipe model file, which this work tree does not have), lint clean.

---

## P2 work log (2026-12-04, later): Stage 1 LSTM autoencoder on UAH (P2-B2)

Branch `feat/b-lstm-ae`. `models/lstm_autoencoder.py` (LSTM encoder -> 16-d latent -> LSTM decoder over the 14 motion features, 16k params); `training/autoencoder.py`; `scripts/train_lstm_ae_uah.py`; `metrics.roc_auc` (tested against a brute-force pair count, ties included). Same 6 leave-one-driver-out folds and 3 seeds as B1/B2. **Trained on the training drivers' normal windows only; epoch chosen by the validation driver's normal-window loss, so no abnormal label is used anywhere before the test.** Score = window reconstruction MSE over available, non-NaN entries.

| Score (test drivers, mean over folds) | normal vs aggressive | normal vs drowsy | normal vs either |
|---|---|---|---|
| AE error, epoch cap 100 (final) | 0.724 ± 0.002 | 0.563 ± 0.001 | 0.634 ± 0.001 |
| AE error, epoch cap 30 (first run) | 0.729 ± 0.001 | 0.575 ± 0.001 | 0.643 ± 0.000 |
| reference: largest |acc| in the window (no training) | 0.724 | 0.581 | 0.644 |
| reference: mean speed variance (no training) | 0.718 | 0.523 | 0.610 |

- **The `07` "done when" is met** (error separates normal from aggressive, AUROC 0.72 on held-out drivers), **but the AE adds nothing over the untrained largest-|acc| score.** On raw UAH motion windows its error mostly tracks how much the signal moves. Reported as a negative result, as protocol rule 8 asks.
- Drowsy is barely separated (0.56), and for driver d01 the error is *lower* on drowsy than on normal trips (AUROC 0.33): that driver's drowsy trips are smoother. A global "abnormal = high error" rule cannot work for that driver. This is the case personalization (P4: per-driver error baseline, `02` 4.6) is meant for.
- First run: every training stopped at the epoch cap of 30 (validation loss still falling), so the cap, not validation, chose the epoch. Raised to 100 (commit `f7163f0`, logged in the config). Validation then chose epochs 40-99; fold 0 still ran to 95-99. Longer training lowered every class's error (normal 0.40 -> 0.36) without improving separation. Both runs are kept: `experiments/baselines/ae_uah_cap30.md`, `ae_uah.md`. The final run took 42 min on CPU.
- Not done: the AE on fused embeddings `z` (`02` 4.4 "run both") needs the fusion model (P3); ablation A6 (AE score as a fusion input) is P3 too. Worth trying before then: per-driver standardized error on each driver's first normal trips (the P4 shrinkage), which directly tests whether d01's inversion is fixable.

Tests **455 passed** (446 + 9), lint clean.

---

## P2 work log (2026-12-04): first baselines on real data, B1 and B2 on UAH

Started on Maruf's "go forward while the datasets download". Branch `feat/b-baselines-uah` (P2-B1). Protocol `docs/04`: leave-one-driver-out with nested validation (6 folds from `uah_splits.json`, test driver i, validation driver i+1), normalization from the training drivers only, B2's epoch chosen on the validation driver, the test driver touched once per fold, 3 seeds. Classes normal / aggressive / drowsy; UAH labels are per trip, so every 5 s window carries its trip's behaviour.

| Model | Window macro-F1 | Balanced acc | Trip acc (majority vote) | Driver spread (std of fold F1) |
|---|---|---|---|---|
| B1 rules (2 thresholds) | 0.466 ± 0.000 | 0.490 | 0.581 | 0.070 |
| B2 sensor-only LSTM (24.7k params) | **0.660 ± 0.003** | 0.668 | **0.894 ± 0.036** | 0.030 |

(± = std over the 3 seeds of the fold-mean; chance macro-F1 is about 0.33.) Full tables, per-class scores, confusion matrices and B1 thresholds: `experiments/baselines/b1_uah.md`, `b2_uah.md`; one row per seed in `experiments/results.csv`.

What the numbers say, and do not say:
- B2 beats the rules by about 0.19 macro-F1 on every fold. B1 is weakest on aggressive (F1 0.36): a single largest-acceleration threshold of about 1 m/s² separates styles poorly. It fails on driver d06 (trip accuracy 0.20).
- **B2 picks very early epochs**: epoch 0 or 1 in 8 of the 18 trainings (folds 4 and 5 mostly epoch 0). Validation macro-F1 peaks almost at once, then drifts down while training loss falls: the model fits the training drivers' style fast and that does not transfer. Regularization and augmentation are the obvious next things, tuned on validation only.
- Trip accuracy (0.89) is the closer analogue of the UAH paper's trip-level task, but the paper's own numbers are **not compared here**; they need checking in R11 first.
- These are motion-only, UAH-only numbers. They say nothing about fusion or about DMD.
- The settings were fixed before any result and not tuned (`configs/baselines_uah.yaml` STATUS line).

Logging note: B1 ran from clean commit `adb18ae`. The B2 rows carry `adb18ae+dirty` only because B1 had just written two untracked output files (`experiments/results.csv`, `experiments/baselines/`), which the logger counts as dirty. `git status` showed nothing else, so the B2 code is `adb18ae`. B2 took 12.7 min on the laptop CPU.

Also on this branch: `WindowDataset(drivers=...)` for leave-one-driver-out; a `.gitignore` fix (`models/` also matched the `src/driverisk/models` package, so new model files there were silently ignored; now `/models/`, root only); the expected "Mean of empty slice" warning for all-NaN features silenced in `normalize.py`. Tests **446 passed** (435 + 11), lint clean.

Not done for the P2 gate yet: B3 camera-only on DMD (needs the Distraction data), B4/B5 clip models, B6/B7 concat fusion (need paired own data or the labelled-synthetic F3 pairing), the LSTM-AE (P2-B2), FA/h and lead-time metrics for these baselines.

---

## P1 work log (2026-12-04): data report, human checks, a UAH units finding

**Data report (P1 gate deliverable).** `scripts/data_report.py` (library `data/report.py`) writes `experiments/data_report.md`: datasets, windows per class per dataset/split and per driver, hours per class, certain events, and the classes each dataset cannot teach. Counts use the `WindowDataset` window rule, and a test checks that they equal what the dataset yields on the stub data. Branch `feat/c-data-report`; tests **433 passed** (425 + 8 new), lint clean. On the real data (UAH 40 trips + 3 DMD sessions, `splits_both.json`) the window totals are 21,080 / 5,332 / 4,855 for UAH train / val / test, the same as the 2026-11-18 run. The report holds counts only (no data, no paths), so it is committed.

**Human checks (Maruf, 2026-12-04).**
- `make webcam`: 884 frames at 29.8 fps, face usable 97%, blinks 12, the 2 s closure seen (EAR 0.07). Maruf says "it is working", but **the yaw / pitch signs are still not confirmed**: the printout does not say which way the head turned, and pitch only moved between -13 and +4 deg.
- `make serve` + dashboard: the server log shows the page, trip creation (201), the WebSocket stream and the summary request. Maruf reports it working; what the gauge and alert feed looked like was not described.

**Finding: the UAH attitude columns are in radians, not degrees, and "yaw" is a heading.** The yaw column spans -3.12 to +3.13 (±π), and the "3 deg span" noted on 2026-11-18 was that span read as degrees. On D1 AGGRESSIVE-MOTORWAY, `-yaw` follows the GPS course with correlation **0.986** (offset std 18 deg after unwrapping), so yaw is a counter-clockwise heading in radians. Roll (-1.9 to -1.2) and pitch (-0.2 to +0.3) are radians too. Effects today: `m_roll` and `m_pitch` hold radians in columns the contract says are degrees, and `m_yaw_rate` is NaN although a 10 Hz turn rate is available. The fix (convert to degrees, `yaw_source: file`) contradicts `docs/03` section 3.1 row "Raw accelerometer rate" and the section 4.4 yaw-rate row, so it waits for Maruf's approval (CONTRIBUTING 0, rule 4). The UAH readme does not describe RAW_ACCELEROMETERS, so the unit comes from the values alone.

**Approved by Maruf the same day; fixed on `fix/b-uah-attitude-radians`, with one change of plan.** Checks over all 40 routes (one-off scripts, not in the repo):

| Check | Result | Consequence |
|---|---|---|
| Attitude unit | yaw spans ±π on 17 routes; roll -1.56 ± 0.01 rad on every route | **radians**: `attitude.unit: rad`, loader converts to deg and stops if a value exceeds 2π |
| GPS course direction | within 1 deg (median) of the bearing from successive lat/lon fixes, all 40 routes | **clockwise compass: verified** (was UNVERIFIED) |
| Yaw as a heading | its rate correlates with the GPS turn rate on 39 of 40 routes (median 0.75 while turning; leads by about 1 s), but the slope is only **0.53** (0.2-0.85 per route) | **plan changed:** `yaw_rate` stays NaN. A derivative would put a wrong, route-dependent scale into a deg/s column. `heading_rate` (GPS) remains the turn rate |
| Lateral axis sign (Y) | against the GPS turn rate: correlation -0.05, slope -0.03 (a lateral axis in m/s² would give about ±1) | **inconclusive, still UNVERIFIED.** The accelerations may be high-pass filtered (sustained cornering removed). Nothing flipped |

After re-processing (`process_uah.py --overwrite`): validator OK on 40 trips; only `m_roll` and `m_pitch` changed (now -89 ± 2 deg and -26..+20 deg); manifests byte-identical, so the split records still match by hash. Contract `docs/03`: section 3.1 accelerometer row and section 4.4 yaw-rate row corrected as approved, plus the 4.4 GPS row now says the course is verified clockwise. Tests: **435 passed** (433 + 2 new: degrees pass-through with a bad unit refused, and a value beyond 2π stops the loader); the roll/pitch test now writes radians and expects degrees, and a real-data check asserts roll reads about -89 deg. Lint clean.

**Still unverified on UAH:** left/right sign of Y, that X is vertical, what event levels 1-3 mean, the video content.

---

## Decisions taken after the Phase 0 gate review (2026-11-13)

| # | Decision | What changed |
|---|---|---|
| 1 | **A10 and A11 approved** (WebSocket `?token=` auth, `recovered` message) | `docs/05` sections 1, 3.6 and 3.8 now describe them; the "pending approval" comments are gone from the code |
| 2 | **ADR-0007 part 2 approved: event/state alert taxonomy** | Alert `type` = 6 event names + `aggressive`, `drowsy`, `distracted`. `aggressive_accel` is now `harsh_accel`. Predictive alerts only for event types (`Alert` validator). The scripted alert is a predictive `micro_sleep`. OpenAPI snapshot regenerated; 3 new tests pin the `Literal` to `schema.EVENT_TYPES + schema.CLASSES[1:]`. ADR-0007 is **Accepted** |
| 3 | **Contract freeze (P0-C2)** | Still blocked on the UAH and DMD inspection. `contract_version` stays `"0.1"` |
| 4 | **History rewrite: leave for now** | Recorded as risk R21 with the contingency. No rewrite, no force-push |
| 5 | **Pending doc edits: approved, all, on branch `docs/c-p0-edits`** | Done in six commits, one per document group: `05`; `03`; `02` + ADR-0002; ADR-0003/0007 + index; `01`; CONTRIBUTING (new section 0, solo mode) + risk register R21/R22 |

Verification after these changes: `mingw32-make lint`-equivalent (`ruff check` and `ruff format --check` on `src tests scripts`) clean; `pytest -m "not slow"` **102 passed** (99 before, plus 3 taxonomy tests); `scripts/demo_stub.py` still works and now raises a state alert (`distracted` in the last run).

Things I want you to know about these edits:
- **`03` documents the rules the code follows, which differ slightly from the wording of fix F10.** For `y_risk` the code (assumption A7, tested) sets -1 when an uncertain event *starts* inside the horizon; F10 said "overlaps". I documented the code's rule in `03` section 7.1.
- **`03` marks as "planned, not implemented"** the manifest column `quality` and the meta keys `posed_segments`, `parked_segments`, `ear_threshold`, `ear_threshold_source` (F20, F9). They need the own-data pipeline (P1-D). The validator does not check them yet.
- **`03` section 4.4 (UAH conversion rules) comes from the UAH paper, not from the files.** It stays unverified until `inspect_uah.py` runs on the real download.
- **F21 added R12 (Ultra-Fusion) with an incomplete citation:** the repo's README only records "Tian et al." and the arXiv number. The PDFs are not in the working folder any more, so I could not copy the title. Please fill it in.
- **CONTRIBUTING solo mode says "merge with `--no-ff`", not "squash"** (F23 proposed squash), because that is how every branch so far was merged and it keeps small commits visible. Tell me if you want squash.
- Not done from the approved list: F13-F17 and F24 (protocol and personalization docs `02`/`04`), F18 (task list `07`), F27 (README licence line), the own-file naming rule in `06` (part of F11). They were not in the approved set.

---

## Phase 0 gate report (2026-11-13)

**Status: code complete, gate check passed locally; open items below need you.**

### Gate check (`00_PROJECT_PLAN.md` section 3 / `07` P0 gate)
Gate text: "make demo-stub runs stub data -> stub features -> toy fusion -> mock API -> dashboard shell."

| Check | Command | Result |
|---|---|---|
| Lint + format | `mingw32-make lint` | passed, 47 files |
| Tests | `uv run pytest -m "not slow"` | **99 passed**, 1 warning (see Surprises), about 107 s |
| Stub pipeline | `mingw32-make demo-stub` | OK: loss 1.454 -> 0.307, alert round-trips through the API |
| Windows shim | `.\make.ps1 lint` / unknown target | passes / rejects with a clear message |
| Real server | `scripts/mock_server.py` on a socket | health, 401 without key, dashboard HTML (200), WebSocket delivered the 10 scripted messages in order over 10.4 s |
| Contract vs code | `tests/contract/test_schema.py` | feature tables in `03` parsed and equal to `schema.py` (16 vision, 14 motion) |
| API vs snapshot | `tests/contract/test_api.py` | OpenAPI equals `docs/openapi_snapshot.json` |
| Clean clone of `dev` | `git clone` -> `uv sync --locked` -> lint -> pytest -> demo | sync 45 s (warm uv cache; a cold download of PyTorch will be slower), lint clean, **99 passed** (168 s), demo identical to the in-place run |
| Stubs vs validator | `tests/contract/test_validate.py` + both stub scripts | all stub trips pass; every rule in contract section 10 has a test that it catches its violation (columns, dtype, time step, range, `inf`, 0/1 flags, undeclared all-NaN, labels, version, mask rule, meta, split leakage, missing driver, events, orphan files) |

**Not verified, and why:**
- **The dashboard page was never opened in a browser** (no browser available to me). It is served and its WebSocket target works (checked with a socket client), but rendering and the gauge/alert display are untested. Please open `make serve` -> http://127.0.0.1:8000/dashboard/ and press "Start demo trip".
- **Mac was not tested.** CI (lint, tests, stub demo) passed on GitHub for `dev` at the `v0.0` commit on ubuntu-latest and windows-latest (run 43440961188).
- **The Colab notebook has not been run** on Colab/Kaggle.
- `make setup` itself (which also installs pre-commit hooks) was not run; the clean clone used `uv sync --locked` directly. Local runs were Windows only; CI added Linux.

### P0 tasks

| Task | State | Notes |
|---|---|---|
| P0-D2 scaffold | done | `feat/d-scaffold`; uv + Python 3.11.18, `uv.lock`, Makefile + `make.ps1`, pre-commit config, `.gitattributes`, `data/README.md` |
| P0-D3 CI | done | `.github/workflows/ci.yml`; green on ubuntu + windows after the first push of `dev` |
| P0-D4 docs into `docs/` | done | `docs/d-relayout`; ADRs in `docs/decisions/`; PDFs untracked |
| P0-C3 validator + WindowDataset | done | `schema.py`, `validate.py`, `splits.py`, `normalize.py`, `datasets.py` |
| P0-A2 / P0-B2 stubs | done | `tests/fixtures/make_stub_vision.py`, `make_stub_motion.py`; generator in `driverisk/data/stubs.py` |
| P0-C4 toy fusion | done | `models/fusion.py`, `training/loop.py`; masked-value invariance and loss-drop tests |
| P0-D7 mock API | done | `serving/schemas.py`, `mock_app.py`, `scripted.py`, snapshot test, WS sequence |
| Dashboard shell (moved from P1-D3, F18) | done, **browser-untested** | `dashboard/index.html` |
| `make demo-stub` | done | `scripts/demo_stub.py` + integration test |
| Human-task packs | done | `docs/human_tasks/` (5 packs, Colab notebook, 2 templates) and tools: `check_phone_log.py`, `annotation_agreement.py`, `inspect_uah.py` (all tested on synthetic inputs only) |
| P0-C1 decisions D1-D8 | partly | defaults taken, recorded below; ADR-0006/0007 written as **Proposed** |
| P0-C2 freeze contract v1.0 | **not done** | blocked on dataset verification; `contract_version` stays `"0.1"` |
| P0-A1 DMD / P0-B1 UAH verification | **blocked (human)** | needs downloads (H1); the inspector is ready |
| P0-D1 GitHub repo settings | **human** | branch protection, labels, project board (GitHub settings, not doable from here) |
| P0-D5 phone app test | **blocked (human)** | needs a phone (H4); checker is ready |
| P0-D6 guide meeting | **human** | one-pager ready (`03_guide_meeting.md`) |
| P0-ALL R8/R9 notes | partly | R8 read in full (notes in `11_implementation_analysis.md`); R9 PDF missing |

### Branches
Work was done on `docs/d-relayout`, `feat/d-scaffold`, `feat/c-utils`, `feat/c-contract`, `feat/c-window-dataset`, `feat/c-toy-fusion`, `feat/d-mock-api`, `feat/c-demo-stub`, `docs/c-p0-docs`, merged with `--no-ff` into `dev`. `dev` and tag `v0.0` are pushed to GitHub (the repo is public); `main` is unchanged on both sides. Commits carry a Claude co-author trailer (the earlier ones name Opus 5.5, the later ones Sonnet 5.5, because the model was switched mid-session).

---

## Assumptions (please confirm or overrule; each is cheap to change now, costly after P1)

| ID | Assumption | Why / source |
|---|---|---|
| A1 | Docs moved to `docs/`; PDFs untracked and git-ignored; **git history not rewritten** | fix F1, F2. Old commits still contain the PDFs. If the repo is public or will be, tell me and we decide on history rewrite |
| A2 | Python 3.11 via uv, CPU PyTorch index, exact `uv.lock` | ADR-0006 |
| A3 | No face detected: `face_visible=0`, `face_conf=0`, other 14 vision features NaN | `03` does not say; F9. Implemented in stubs and the validator |
| A4 | `perclos_*` are NaN until 10 s of history exist | `03` does not say; F9. Not enforced by the validator (feature extractor does not exist yet) |
| A5 | Window label = majority over labelled steps; -1 if under 50% labelled or tied | `03` section 7 is silent; F10. `datasets.window_label` |
| A6 | Driver key = `<dataset>:<driver_id>` for splits and personalization | ADR-0007 part 1 |
| A7 | `y_risk[h]` = 1 if a non-uncertain event starts in (window end, end + H]; -1 if the trip has no annotation, the horizon passes the trip end, or an uncertain event starts in the horizon | `03` is silent; F10. Meta key `events_annotated` (default true) and event key `uncertain` are my additions |
| A8 | Mock `windows_required = 600`; real value set in P4 | `05` example only |
| A9 | ~~Alert types stay as in `05`~~ **Superseded 2026-11-13:** event/state taxonomy of ADR-0007 part 2 (approved) | `05` section 3.4, `schemas.py` |
| A10 | WebSocket auth by `?token=` (REST keeps `X-API-Key`) | **Approved 2026-11-13**; in `05` section 1 and 3.6 |
| A11 | Added WS message `recovered` | **Approved 2026-11-13**; in `05` section 3.6 |
| A12 | OpenAPI snapshot at `docs/openapi_snapshot.json` (as `05` says), mock app in `src/driverisk/serving/mock_app.py` with `scripts/mock_server.py` as a wrapper | F19; `03` section 9 and `05` section 5 disagree on the location |
| A13 | Stub pairing: UAH-like = motion_only, DMD-like = vision_only, own-like = paired; stub class mixes follow the real datasets (no distraction in UAH, no aggressive in DMD) | stubs only |
| A14 | Unparseable timestamps/rows in phone logs are reported, never repaired | `phone_log.py` |
| A15 | Inter-annotator agreement uses 10 Hz raster kappa + one-to-one IoU matching at 0.5 | `06` names kappa or IoU without details |

A10 and A11 were approved and `05` was edited to match; `contract_version` stays `"0.1"` because the contract is still a draft until the P0-C2 freeze.

---

## Status of the proposed fixes (F1-F27 in `11_implementation_analysis.md`)

| Fix | State |
|---|---|
| F1 re-layout, F2 PDFs untracked | done |
| F3 ADR-0006, F4 reports README + consent template | done (ADR Proposed; consent template unapproved) |
| F5 schema.py as code source of truth | done (+ contract test against `03`) |
| F6 `mask_v`/`mask_m` naming | done in code and in `02`, `03` |
| F7 separate `e_clip` tensor | documented in `02`, `03`, ADR-0002; no code yet (the video branch comes in P3) |
| F8 all-NaN declaration | documented in `03` section 10 (the validator already enforces it via meta `all_nan_columns`) |
| F9, F10, F11 | implemented as assumptions A3-A7 and now documented in `03`; F9's `ear_threshold*` meta keys are planned |
| F12 taxonomy | done (code, snapshot, `05`, ADR-0007 Accepted) |
| F19 | done: `05` section 3.8 lists every request/response; open: severity mapping and the meaning of `confidence` (P4) |
| F20 `quality`, posed/parked segments | documented in `03` as **planned**; not implemented |
| F21 literature corrections | done in `01`, ADR-0003 (R12 citation incomplete, see above) |
| F22 Windows shim + Windows CI | done (CI green) |
| F23 CONTRIBUTING solo mode | done (`--no-ff` instead of squash) |
| F25 UAH unit/axis rules | documented in `03` section 4.4 from the paper; implementation needs P1-B1 and a real file |
| F26 risk R21, R22 | done |
| F13-F18, F24, F27 | **not started**; they belong to doc edits and phases named in the analysis |

**Pending doc edits:** none of the approved ones. Not yet approved or done: F13-F18, F24 (`02`, `04`, `07`), F27 (README licence line), and the own-file naming rule in `06`.

---

## Surprises and findings

- **Live-server check found a gap the tests could not:** uvicorn had no WebSocket library, so the dashboard's `/stream` would have failed in a browser while all the API tests passed (the in-process test client does not use uvicorn). Added `websockets` (reason in the commit and ADR-0006).
- **Library versions are very recent:** pandas 3.1, NumPy 2.4, PyTorch 2.15, Pydantic 2.14, FastAPI 0.162, Starlette warns that `httpx` in its test client is deprecated and suggests `httpx2` (exists on PyPI, 2.16.0). Not changed: it is a warning only. Decision for you: switch the dev dependency to `httpx2` or ignore.
- `FastAPI RequestValidationError.errors()` has no `include_input` argument; the error envelope strips `input`/`ctx` itself so request data is never echoed.
- Test time grew from about 40 s (77 tests) to about 107 s (99 tests) between runs, mostly from regenerating stub data per session and machine load; not investigated.
- Line endings: `.gitattributes` forces LF (and CRLF for `.ps1`); git still warns on Windows checkouts about CRLF conversion.
- This machine has only Python 3.12 and no `make` (only `mingw32-make`); uv's installation was done by downloading its release binary after `pip install uv` hung. uv lives in `C:\Users\Maruf\.local\uv-bin` (not on PATH).

---

## What I need from you (short)

1. ~~Approve or change A10, A11 and ADR-0007 part 2~~ **Done 2026-11-13.**
2. **Open the dashboard** once and tell me whether it looks right (`make serve`, then http://127.0.0.1:8000/dashboard/, "Start demo trip"). The alert type shown is now `micro_sleep` (predictive).
3. ~~History rewrite~~ **Decided: leave it for now** (risk R21).
4. **Start the long-lead human tasks** (`docs/human_tasks/README.md`): DMD registration and UAH download (H1), missing papers (H10), guide meeting (H5), phone and passenger for the app test (H4, H6).
5. ~~Say go for P1~~ **Given 2026-11-13 ("go ahead for the next hour, do what is best").**
6. **Run `make webcam`** (or `.\make.ps1 webcam`) once and follow the check in `scripts/webcam_features.py`: look ahead, turn right, look up, blink, close your eyes 2 s. Tell me whether yaw is positive for "right" and pitch positive for "up", and send the printout.
7. **Agree the event thresholds** in `configs/events.yaml` with the guide (they are my proposals, see below).

## Next (P1, remaining)
All P1 tasks now exist in code (see the 2026-11-16 logs below), all tested on synthetic data only. What is left is data, not code: the UAH and DMD downloads (H1), the phone-app test (H4) and the first pilot trips (H6); then the integration run on real files and the P1 gate review.

---

## First real data (2026-11-18): UAH-DriveSet and three DMD drowsiness sessions

Maruf downloaded UAH-DriveSet v1 (all 40 routes, 6 drivers, 524 min) and three DMD drowsiness sessions (gA/1, gA/5, gB/6, session s5) and extracted them under `data/raw/` (git-ignored; both licences forbid redistributing the data). This is the first time any loader met real files. Tests: **408 passed** (11 of them run only where the real data exists). Branch `fix/b-uah-real-files`, merged.

**Result: all 40 UAH routes convert and pass the contract validator; the DMD parser reads all three annotation files with no unknown label.** The full chain (make_splits -> `WindowDataset` -> normalization -> toy fusion forward pass) runs on the real processed UAH: splits 4/1/1 drivers (26/7/7 trips), 21,080 / 5,332 / 4,855 windows, classes normal / aggressive / drowsy all present, no unexpected NaN columns.

### What the real files contradicted (all fixed and tested; docs 03 section 3.1, 4.4 and the human-task pack corrected)
| Assumption (from paper / memory) | Reality | Fix |
|---|---|---|
| Folder names are `...-D1-NORMAL-SECONDARY` | 10 of 40 are `NORMAL1` / `NORMAL2` | regex accepts a digit; behaviour normalised, raw kept in meta |
| `RAW_GPS` has 9 columns | **12** (the first 9 as assumed, last three 0) | config |
| Lane state 2 = detected | states **1 and 2** carry offsets; 0, -1, -9 do not (state 2 only would have dropped 8% of valid data) | `lane.valid_states: [1, 2]` |
| `yaw_rate = d(unwrap(yaw))/dt` (contract 4.4) | the yaw column spans about **3 deg per route**: it is phone attitude, not a heading, so the rule would have produced noise | `yaw_rate` is NaN for UAH; turn rate = `heading_rate` from GPS course |
| Accelerometer 11 vs 12 columns (docs disagreed) | **11** | docs fixed |
| Timestamps strictly increasing | 32 of 40 files repeat a timestamp in 4-5 start-up rows (`active` = 0), 150 rows in all; D6 DROWSY-MOTORWAY ends with an **exact copy of its last 10 s**; two events files are unsorted; one is empty; some folders hold `*.txt~` backups | last row of a repeated timestamp kept, exact duplicates dropped, events sorted, empty = no events, backups ignored; all counted in each trip's meta |
| `inspect_uah.py` always works | crashed on the text-only OpenStreetMap file | fixed |

Confirmed as assumed: G units with no gravity in any axis (largest value 0.66 G); **Z is longitudinal with + forward** (Z is negative in 100% of braking events and positive in 87% of acceleration events); event codes 1 braking, 2 turn, 3 acceleration; speed in km/h; the accelerometer `active` flag agrees with "GPS speed above 50 km/h" 99% of the time; accelerometer 10 Hz, GPS 1 Hz.

**P1-B3 check passed on real data:** inertial events per hour above 50 km/h: aggressive 166, drowsy 63, normal 31.

### Still unverified on UAH
Left/right sign of the lateral axis (Y), that X is vertical (only that it is not longitudinal), GPS course is clockwise, what event levels 1-3 mean, the video content (nobody has opened a UAH video).

### DMD findings (three drowsiness sessions) and a decision for you
- Format as assumed: `openlabel` -> `actions` (`type`, `frame_intervals`, end inclusive); 1280x720 at 29.76 fps; annotation frame counts 5481 / 5287 / 5410 against 5480 / 5287 / 5410 video frames (gA_1 has one extra annotated frame). Label names seen: `eyes_state/{open,close,opening,closing,undefined}`, `blinks/blinking`, `yawning/Yawning with hand|without hand`; the 8 are now marked verified. Occlusion labels (face / body / hands) exist per the readme but did not appear in these three files.
- **Only 12-20% of steps get a class (all `drowsy`); the rest are unlabelled, and there is no `normal` at all.** The session s5 activities (safe driving, sleepy driving, microsleep) are not in the JSON. Micro-sleep events kept: 6 / 4 / 1; 22 / 26 / 12 closures were shorter than 1 s and rejected (blink-length).
- **Decision needed (guide-level):** where does the `normal` class for DMD come from? Options: (a) take `normal` from the DMD **Distraction** set, whose `driver_actions/safe_drive` label is the normal-driving label (names still unverified until it is downloaded), and use the drowsiness sessions only as positive evidence; (b) label "eyes open, no closure, no yawn" stretches of the drowsiness sessions as normal, which risks calling early sleepy driving normal. I recommend (a).

### DMD video -> features, run on the three real sessions (2026-11-18, later)
`scripts/process_dmd.py` (library: `data/dmd_trips.py`) runs MediaPipe over the face videos (about 35 frames/s, 80-90 s per session, face found in 99.8-100% of frames), caches landmarks in `data/interim/dmd/`, builds contract trips and validates them: **3 trips, 0 validator errors** (`dmd_d01_20190314_01`, `dmd_d05_20190313_01`, `dmd_d06_20190313_01`; subject numbers run across groups, so `gB/6` is `d06`: assumption). Annotation frame counts equal the video's, except gA_1 (annotation 5481, video 5480).

**First real validation of the vision features, against the human eye-state annotation (11,738 labelled frames):**
- Annotation frame numbers line up with the face video: best shift 0 or -1 frame (no shift needed).
- Annotated closed eyes read EAR 0.03-0.07, open eyes 0.25-0.34.
- The generic threshold 0.21 gave F1 0.89 pooled (F1 0.81 on gA_1, whose open eyes are low: median 0.25, 5th percentile 0.19, so 315 false closures; 0.97-0.99 on the other two). Anywhere from 0.14 to 0.17 gives about 0.98. **`ear_threshold` is now 0.15** (`configs/vision.yaml`, evidence in the comment). Caveat: chosen on 3 subjects that may land in a test split later; re-check on DMD training drivers once enough exist. gA_1 is the case for per-driver calibration (P4).
- The check is a regression test (`tests/integration/test_real_datasets.py`, F1 above 0.95), skipped where the cache is absent.

**Combined UAH + DMD run (splits, `WindowDataset`, mixed batch, toy fusion forward):** works, and shows the limit: the 3 DMD sessions give about 170 windows per split (88% unlabelled, only `drowsy` labelled), so a batch of 64 windows held no camera window at all. **The vision side has far too little data to train**; the remaining drowsiness files, the Distraction set and own recordings are needed, and fusion training will need a modality-balanced sampler (P3).

### Next
1. Download the DMD **Distraction** set (and, later, the remaining Drowsiness files) and check its labels.
2. Run the loaders again after any change: `uv run python scripts/process_uah.py data/raw/uah_driveset --out data/processed/uah --keep-going --overwrite`.
3. The DMD loader still only does labels; video -> vision-feature parquet (frame-by-frame MediaPipe on face videos, 1280x720) is the next code task and takes a long time to run (about 5,400 frames per session).
4. The P1 gate needs: UAH done (yes), DMD vision features from real video (not yet), own pilot data (needs phone test and recordings).

---

## P1 work log (2026-11-16, later): four parallel agents, preview window, mock fixes

Phase: **P1 Data and features**. Four sub-agents each worked test-first in their own git worktree and branch. I reviewed every diff (purely additive apart from one comment line in `motion.py`), merged with `--no-ff`, and ran lint plus the full suite on the combination. Tests: **384 passed** (222 before the agents), lint clean. **Nothing here has touched real data**: UAH and DMD are not downloaded and no real recording exists.

| Task | Branch | State | Notes |
|---|---|---|---|
| Live preview for `make webcam` | `feat/a-webcam-preview` | done, **window never opened by me** | mirrored view, landmarks, live EAR open/closed, head angles, gaze, blink count, `q`/Esc; `--no-preview` for headless |
| P1-D3 dashboard | `feat/d-dashboard` | done, **never opened in a browser** | trip list, gauge, alert feed with evidence, degraded banner, trip summary; 58 static tests; the agent ran its script under Node with a fake DOM |
| Mock consistency | `fix/d-mock-consistency` | done | trip gets `ended_at` after its stream; `drv_demo` is ready (600/600) like the stream says |
| P1-C2 splits | `feat/c-splits-labelmaps` | done, stub data only | `scripts/make_splits.py` writes a frozen `splits.json` (holdout, nested leave-one-driver-out folds, personalization split, input hashes); `--verify`; deterministic |
| P1-C1/A3 DMD labels | same | done, **every DMD label name unverified** | `data/dmd.py` parser for OpenLABEL/VCD-style JSON, `configs/label_map_dmd.yaml` |
| P1-B1 UAH loader | `feat/b-uah-loader` | done, synthetic tree only | `data/uah.py`, `scripts/process_uah.py`, `configs/uah.yaml`, `configs/label_map_uah.yaml`; fails loudly (`UAHFormatError`) when a real file differs; prints per-behaviour event counts |
| P1-D1 own-data pipeline | `feat/d-own-pipeline` | done, synthetic recording only | `data/own.py`, `scripts/process_own.py`, `configs/own.yaml`; tap-based clock sync recovers offset and drift well inside 100 ms on synthetic data; a missing or ambiguous sync event raises `SyncError` |

### New assumptions from the agents (please confirm or overrule; full lists are in each module's docstring)
| ID | Assumption | Where |
|---|---|---|
| A29 | Split file: each dataset gets its own random stream (seed + dataset name); defaults seed 0, fractions 70/15/15; leave-one-driver-out only for `uah`, fold i tests driver i and validates on driver i+1, needs at least 3 drivers; the input hash ignores the `split` column and input names are stored relative | `make_splits.py`, `configs/splits.yaml` |
| A30 | Personalization split: order from `<yyyymmdd>_<nn>` in the trip id; calibration = first K = 2 normal trips; evaluation = trips after the last calibration trip; a driver needs 4 trips or is reported "not enough data". Doc `04` 2.2 is silent on several points | `splits.py` |
| A31 | DMD parser reads only `actions` with `frame_intervals` (end inclusive); class per 10 Hz step by majority (A5 rule), non-normal beats normal inside a frame, conflicting non-normal classes give -1; eye closure of 1 s to under 3 s = `micro_sleep`; off-road gaze of 2 s or more = `distraction_episode` (the 2 s and the 0.5 s merge gap are proposals) | `dmd.py` |
| A32 | UAH layouts (accelerometer 11 columns, GPS 9, lane 5, events 6), units (G, km/h), axes (Z longitudinal, Y lateral, X vertical without gravity), lane state 2 = detected, events are points in time, all severity levels kept. **The repo docs disagree on the accelerometer column count (11 in doc 11, 12 in the human-task pack and its test); the loader uses 11** | `configs/uah.yaml`, `uah.py` |
| A33 | Own pipeline: phone clock is the reference; one tap pair in each of the first and last 120 s while speed is at most 0.5 m/s; drift corrected only above 50 ms (contract 8.4); camera tap times come from new optional trip-sheet columns `video_sync_start_s` / `video_sync_end_s`; the visual blink sync of `06` is not used because it cannot reach 100 ms; class labels from a `trip_id,class,onset_s,offset_s` CSV; `quality` goes into meta, not the manifest | `own.py`, `configs/own.yaml` |

### Open questions raised by the agents (your call; none blocks the next step)
1. Commit frozen `splits.json` files, and where? The default `data/processed/splits.json` is git-ignored. Keep the seed at 0?
2. DMD: is a 2 s minimum right for `distraction_episode`? What about `talking_to_passenger` and `change_gear`? Label DMD drowsiness sessions at session level?
3. **UAH events below 50 km/h are "not logged", but `y_risk` treats those stretches as 0.** Should `WindowDataset` mask risk targets outside the logged speed segments? This is a contract change; nothing was changed. Should level-1 UAH inertial events count as harsh? (the loader keeps all)
4. Approve adding `video_sync_start_s` / `video_sync_end_s` to the trip-sheet template and doc `06` section 6, and how people read them off the video (tap sound in the audio, or the frame where the finger hits)?
5. Doc `06` section 5 step 8 still names raw files without the `own_` prefix (open fix F11); doc `04` section 1 says blinks pin the sync, which contradicts `06`.
6. Add `quality` to `schema.MANIFEST_COLUMNS` now? Should `webcam_features.py` write a small sidecar with the EAR threshold?
7. Dashboard: the 0.4 / 0.7 gauge bands are display-only until the P4 severity mapping exists.

### Not verified
- No real data of any kind. UAH, DMD and logging-app formats come from documents and memory and are marked UNVERIFIED in code; the first real download will probably break something, and the loaders are built to say exactly what.
- No integration run of UAH loader -> splits -> `WindowDataset` on one tree (each was tested alone, plus the validator). That is the first thing to do when UAH arrives.
- The preview window and the dashboard were never seen by a human; the head-pose signs and the EAR threshold after the aspect-ratio fix still wait for the next webcam run.
- Agent process notes: one agent briefly created a stray folder through a bad path (removed and checked); two used a shell heredoc once instead of the file tools (results checked and committed).

---

## P1 work log (2026-11-16): vision features

Phase: **P1 Data and features**, workstream A (vision). Branches `feat/a-vision-features`, `feat/a-face-landmarker`, merged into `dev`. Tests: **211 passed** (186 before), lint clean, `uv lock --check` clean.

| Task | State | What it is |
|---|---|---|
| P1-A1 vision features | done in code, **synthetic landmarks only** | `features/vision.py`: EAR (both eyes, mean), MAR, head yaw/pitch/roll from the face transform, iris-based gaze proxy with head-pose fallback, face-confidence proxy, per-step means, no-face rule, mask rule. 23 tests with landmark geometry whose answers are known exactly, incl. causality and the contract validator |
| P1-A2 PERCLOS, blink, eye_closed | done in code, synthetic only | causal; global EAR threshold 0.21 from `configs/vision.yaml` until per-driver calibration; threshold and source go into trip meta |
| MediaPipe adapter | done, smoke-tested | `features/face_landmarker.py` with the real `mediapipe==1.2.3` and model: runs, returns NaN for frames without a face, timestamps forced to increase. **Never run on a real face** |
| Webcam check | ready, **not run** | `make webcam` / `.\make.ps1 webcam`: 30 s, prints ranges and blink counts, saves a plot under `demo_out/vision/` (git-ignored). Nothing is recorded |
| Dependency | done | MediaPipe is an optional uv group `vision` (ADR-0006 updated); CI does not install it, so the adapter test is skipped there |

I did **not** switch on your webcam: it is reachable from this machine, but filming you without asking is not mine to do, and the sign check needs you to make the movements.

### First real-face webcam run (2026-11-16, Maruf's laptop camera, 30 s, 30 fps)
Worked: eyes open EAR about 0.33-0.40, closed about 0.08, so the 0.21 threshold separates them; 11 blinks, a long closure, 95% of steps usable. Found and fixed (`fix/a-vision-real-face`, 6 new tests, 217 passed):
1. EAR was about 1.33x too large on a 4:3 camera, because MediaPipe divides x by the width and y by the height. Distances are now taken in width units; the adapter returns the frame size.
2. EAR jumped to 0.8-1.6 and gaze yaw to -170 deg with the head turned 50-65 deg. Distances now include MediaPipe's z, eyes are not read beyond |yaw| 35 deg (no eye state rather than a wrong one), and the iris offset is clamped to 1.5.
3. **Head-pose signs still open:** yaw went to -66 deg first (about 1.5 s), +58 deg at 13 s, pitch +46 deg at 15.5 s. Waiting for Maruf to say which way the first turn went. Baseline pitch was about -7 deg (camera above the face), which the personal baseline will absorb.
The EAR threshold 0.21 was set before fix 1; after it, open-eye EAR will read lower (about 0.25-0.30), so the threshold must be re-checked on the next run.

### New assumptions (please confirm or overrule)

| ID | Assumption | Where |
|---|---|---|
| A24 | Eye sides are the driver's: `ear_left` = driver's left eye = MediaPipe points 362/385/387/263/373/380, iris 473. Frames must not be mirrored | `vision.py` |
| A25 | Head pose sign convention: positive yaw = head turned to the driver's right, positive pitch = looking up, positive roll = tilt towards the right shoulder, derived assuming MediaPipe's camera frame is x right, y up, z towards the camera. **Unverified on a real face**; the webcam check decides | `vision.head_pose` |
| A26 | `face_conf` = share of the 468 mesh points inside the image (the Face Landmarker gives no per-face score) | `vision.frame_features` |
| A27 | Gaze proxy = head pose + gain x iris offset (30 deg per half eye-width, 20 deg per eye-height), head pose only while the eyes are closed; off-road = \|yaw\| > 20 deg, pitch < -15 deg or > 20 deg. All placeholders, to calibrate on webcam and DMD | `configs/vision.yaml` |
| A28 | `blink` = 1 on the step the eye reopens after a closure of at most 0.4 s; longer closures are not blinks (micro-sleep candidates for the annotation/event side). Step flags come from step means, not per-frame maxima | `vision.py` |

### Not verified
- Nothing has seen a real face. The landmark indices, the eye sides and the head-pose signs come from the MediaPipe Face Mesh layout as I know it and from first principles; the webcam check is the first real test.
- The EAR threshold 0.21 is generic. Per-driver calibration is P4 (and DMD needs the default always).
- Frame rates other than 30 fps were tested only with a hand-made sparse sequence.

---

## P1 work log (2026-11-13, autonomous hour after "go")

Branches `fix/d-make-ps1-uv-path`, `feat/c-metrics`, `feat/d-experiment-log`, `feat/b-motion-features`, `feat/b-events`, `feat/c-augment`, all merged into `dev` with `--no-ff`. Tests: **186 passed** (102 before this hour), lint clean. Every module was written test-first; the expected numbers in the metric tests are worked out by hand in comments.

| Task | State | What it is |
|---|---|---|
| `make.ps1` finds uv | done | `make serve` now works in a fresh PowerShell; tested with uv off PATH |
| P2-C1 metrics library (moved up) | done, synthetic cases only | `evaluation/metrics.py`: macro-F1, per-class P/R/F1, confusion matrix, balanced accuracy, ECE (classes and binary), Brier, PR-AUC per horizon, alerting metrics (FA/h, recall, lead time, early-warning rate), pooling over trips, `alerts_from_scores`, `select_threshold` |
| Robustness degradations (04 §3.4, F24) | done | `evaluation/robustness.py`: modality masking (random or contiguous), noise at a given SNR, time-offset shift, `robustness_curve`. "Phone moved" is not here: it needs the raw IMU, so it goes with the motion code |
| P1-D4 experiment logging | done | `utils/experiment.py` + `experiments/README.md`: run folder, config/meta/metrics, `results.csv` |
| P1-B2 motion features | done on **synthetic data only** | `features/motion.py`: all 14 features from raw phone IMU + GPS, causal. On a synthetic drive with a rotated phone it recovers `acc_long`/`acc_lat` with RMSE 0.024 m/s^2 and correlation above 0.999 |
| P1-B3 event detector | done on synthetic frames only | `features/events.py` + `configs/events.yaml`: harsh_accel, harsh_brake, sharp_turn, lane_weave |
| P1-C3 normalization + augmentation | normalization was done in P0; augmentation done | `data/augment.py`: motion jitter, scale and axis rotation (in physical units), vision jitter, random face-not-found steps; `WindowDataset(..., transform=Augmenter(...))`, off by default. Magnitudes in `AugmentConfig` are proposals; tune on validation only |

### New assumptions (please confirm or overrule)

| ID | Assumption | Where |
|---|---|---|
| A16 | Macro-F1 averages over the classes present in the truth (UAH has no `distracted`, DMD no `aggressive`); pass `classes=` to force a set. A class that is predicted but absent from the truth counts as errors for the true class, not as a zero-F1 term | `metrics.macro_f1` (F15) |
| A17 | Alerting rules (fix F15): an event's window is `[onset - 5 s, offset + 2 s]`; an alert inside any event window, certain or uncertain, is never a false alarm; an event is detected by an alert in `[onset - 5 s, offset]`, lead time = onset minus the earliest such alert (negative = late); FA/h = false alarms / hours outside all event windows, excluded (posed) time and, if given, outside the evaluated range (UAH: speed above 50 km/h); trips pool by summing counts. `doc 04` still says something looser; **not edited** | `metrics.alerting_metrics` |
| A18 | Forward axis from regression of horizontal acceleration on the GPS speed change over the whole trip, up axis from stationary moments (fallback: trip mean). Replaces the contract's "first stationary-to-driving transition". Alignment fails cleanly (axis features NaN) when the speed profile has no acceleration | `motion.estimate_alignment` |
| A19 | `speed` and `heading_rate` are **held** from the latest GPS fix (NaN and `gps_valid = 0` after 2 s), not interpolated, so the features are causal and identical on the phone. The contract word "interpolated" is not followed | `motion.py` |
| A20 | Sign convention: left turn is positive for `acc_lat`, `yaw_rate` and `heading_rate` (`heading_rate = -d(compass)/dt`). The UAH yaw sign still has to be checked on the real files (F25) | `motion.py` |
| A21 | `lateral_drift_5s` without lane data is a proxy (std over 5 s of the detrended double integral of `acc_lat`); an indicator of weaving, not a lane position | `motion.py` |
| A22 | Run folders live in `experiments/runs/<run_id>/` (already git-ignored), not `experiments/<run_id>/` as `04` and CONTRIBUTING say; `results.csv` stays in `experiments/` | `utils/experiment.py` |
| A23 | Event thresholds in `configs/events.yaml` (harsh accel +2.5, harsh brake -3.0, sharp turn 2.5 m/s^2, lane weave 0.5 m with 3 excursions) are **my placeholders**, not from a paper. Per the contract they must be agreed with the guide and then frozen before any model evaluation | `configs/events.yaml` |

### Not verified (honest list)
- **Nothing here has touched real data.** Motion features and events are checked on synthetic signals I generated; they may still break on real phone logs (clock jitter, irregular sampling, spikes, phones that report linear acceleration instead of raw). Run `scripts/check_phone_log.py` and then the extractor on the first real pilot trip.
- The synthetic phone has no gyro bias, no GPS outliers and perfectly regular 50 Hz IMU timing.
- UAH specifics (G units, Z longitudinal, km/h, yaw angle sign) are not applied anywhere yet; that is the UAH loader (P1-B1).
- The metrics library was not cross-checked against sklearn (not a dependency); expected values were computed by hand.
- Doc `04` was not updated for A16, A17 and A22.
