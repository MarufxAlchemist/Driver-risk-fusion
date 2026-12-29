# UAH Motion Event Threshold Evaluation

**Task:** P1-B3 — Motion Event Detector Threshold Tuning  
**Status:** PROPOSED — pending guide approval  
**Dataset:** UAH-DriveSet  
**Drivers:** d01–d06

## 1. Objective

Evaluate the existing motion event detector against UAH logged events and tune thresholds for:

- `harsh_brake`
- `harsh_accel`
- `sharp_turn`

The `lane_weave` detector is not evaluated: UAH does not log lane-weave events, so there is nothing to compare its output with. Its settings are unchanged.

The objectives are to:

- Measure the detector's current performance.
- Tune event thresholds using logged UAH annotations.
- Report found, missed, and extra events.
- Evaluate logged severity levels 1, 2, and 3 separately.
- Use leave-one-driver-out (LODO) evaluation: tune on five drivers and test on the sixth, rotating through all six drivers.
- Test braking and acceleration thresholds in 0.1 m/s² increments around the candidate ranges.
- Keep all selected thresholds proposed until reviewed and approved by the project guide.

## 2. Evaluation Method

### Dataset

The evaluation uses the UAH-DriveSet dataset:

- 40 trips.
- 6 drivers: d01–d06.
- Driving conditions include normal and aggressive trips.
- Logged event annotations are used as the reference for evaluating detector output.

### Event scoring

The detector output is compared with the logged UAH event annotations, using these rules:

- Only events at a speed of at least 50 km/h count, because UAH does not log events below that.
- A detected event matches a logged event when their start times are at most 1 second apart.
- Matching is one-to-one: each logged event and each detected event is used at most once.

The evaluation reports:

- **Found:** annotated events matched by the detector.
- **Missed:** annotated events not detected.
- **Extra:** detector events without a matching annotation.

Precision, recall, and F1-score are calculated from the event matches.

### Leave-One-Driver-Out evaluation

Six folds are used.

For each fold:

1. Five drivers are used to select the event threshold.
2. The remaining driver is held out for testing.
3. The process is repeated until every driver has been used as the held-out driver.

This evaluates whether the selected thresholds generalize to an unseen driver.

### Threshold search

Candidate thresholds are evaluated independently for each event type.

Braking and acceleration use a finer search with 0.1 m/s² increments around the candidate ranges. The selected threshold is the candidate with the best training-set F1-score, using precision and threshold magnitude as tie-breakers.

The final thresholds remain proposed until guide approval.

## 3. Original-Configuration Baseline

The original guessed thresholds are stored in `configs/events_original.yaml`:

| Event | Original threshold |
|---|---:|
| Harsh brake | −3.00 m/s² |
| Harsh acceleration | 2.50 m/s² |
| Sharp turn | 2.50 m/s² |

Running the evaluation with this configuration:

`uv run python scripts/evaluate_events_uah.py --config configs/events_original.yaml`

produced the following baseline:

| Event | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 8 | 267 | 3 | 0.056 |
| Harsh acceleration | 0 | 175 | 0 | 0.000 |
| Sharp turn | 0 | 197 | 20 | 0.000 |

These results show that the original thresholds were too restrictive for detecting the logged events, particularly for acceleration and sharp turns.

This provides the original baseline for comparison with the proposed configuration.

## 4. Proposed-Configuration Baseline

Using the proposed thresholds in `configs/events.yaml`, the fixed-configuration evaluation produced:

| Event | Proposed threshold | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|---:|
| Harsh brake | −1.20 m/s² | 159 | 116 | 30 | 0.685 |
| Harsh acceleration | 0.80 m/s² | 93 | 82 | 128 | 0.470 |
| Sharp turn | 1.00 m/s² | 89 | 108 | 297 | 0.305 |

The proposed configuration improves F1 for all three event types compared with the original configuration. It also reduces extra braking detections substantially.

Acceleration and sharp-turn detection still produce a considerable number of extra detections, so their results require further review.

## 5. LODO Threshold Selection

Thresholds were selected using the training drivers in each fold and evaluated on the held-out driver.

The braking and acceleration candidate grids use 0.1 m/s² increments.

The finer search included:

- Braking candidate: −1.10 m/s².
- Acceleration candidate: 0.80 m/s².

The best braking threshold was −1.20 m/s² in all six folds. Acceleration selected 0.80 m/s² in five folds and 0.90 m/s² for d05.

### 5.1 Harsh Braking

| Held-out driver | Selected threshold | Train F1 | Test F1 | Found | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| d01 | −1.20 | 0.675 | 0.746 | 25 | 11 | 6 |
| d02 | −1.20 | 0.665 | 0.780 | 32 | 15 | 3 |
| d03 | −1.20 | 0.702 | 0.615 | 28 | 31 | 4 |
| d04 | −1.20 | 0.701 | 0.581 | 18 | 18 | 8 |
| d05 | −1.20 | 0.707 | 0.585 | 24 | 28 | 6 |
| d06 | −1.20 | 0.661 | 0.800 | 32 | 13 | 3 |
| **Pooled** | — | — | **0.685** | **159** | **116** | **30** |

The selected threshold remained −1.20 m/s² across all six folds.

### 5.2 Harsh Acceleration

| Held-out driver | Selected threshold | Train F1 | Test F1 | Found | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| d01 | 0.80 | 0.477 | 0.000 | 0 | 0 | 6 |
| d02 | 0.80 | 0.442 | 0.549 | 28 | 19 | 27 |
| d03 | 0.80 | 0.472 | 0.444 | 6 | 8 | 7 |
| d04 | 0.80 | 0.479 | 0.440 | 20 | 18 | 33 |
| d05 | 0.90 | 0.488 | 0.303 | 10 | 31 | 15 |
| d06 | 0.80 | 0.476 | 0.447 | 19 | 16 | 31 |
| **Pooled** | — | — | **0.441** | **83** | **92** | **119** |

The selected threshold was 0.80 m/s² in five folds and 0.90 m/s² in one fold.

The acceleration results show variation across drivers and a relatively high number of extra detections.

### 5.3 Sharp Turn

| Held-out driver | Selected threshold | Train F1 | Test F1 | Found | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| d01 | 1.00 | 0.312 | 0.254 | 9 | 13 | 40 |
| d02 | 1.00 | 0.309 | 0.269 | 7 | 14 | 24 |
| d03 | 1.00 | 0.308 | 0.275 | 7 | 8 | 29 |
| d04 | 1.00 | 0.298 | 0.400 | 8 | 4 | 20 |
| d05 | 1.00 | 0.285 | 0.436 | 17 | 14 | 30 |
| d06 | 1.00 | 0.329 | 0.282 | 41 | 55 | 154 |
| **Pooled** | — | — | **0.305** | **89** | **108** | **297** |

The selected threshold remained 1.00 m/s² across all six folds.

Sharp-turn detection has a high number of extra detections, indicating that the current detector needs further refinement.

### 5.4 Pooled LODO Results

| Event | Found | Missed | Extra | Pooled F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 159 | 116 | 30 | 0.685 |
| Harsh acceleration | 83 | 92 | 119 | 0.441 |
| Sharp turn | 89 | 108 | 297 | 0.305 |

The pooled LODO results use the threshold selected independently in each training fold. They are therefore distinct from the fixed proposed-configuration baseline in Section 4.

## 6. Severity-Level Evaluation

UAH annotations contain severity levels 1, 2, and 3.

The primary evaluation includes all three levels. A separate severity-specific LODO evaluation was also conducted using only levels 2 and 3.

For this analysis, thresholds were selected using the training drivers and evaluated on the held-out driver. Detections that do not match a level 2–3 annotation count as extra detections.

### 6.1 Braking — Levels 2 and 3 Only

| Held-out driver | Selected threshold | Found | Missed | Extra | Test F1 |
|---|---:|---:|---:|---:|---:|
| d01 | −1.70 | 11 | 3 | 7 | 0.688 |
| d02 | −1.80 | 8 | 3 | 2 | 0.762 |
| d03 | −1.80 | 2 | 4 | 3 | 0.364 |
| d04 | −1.70 | 5 | 2 | 4 | 0.625 |
| d05 | −1.80 | 1 | 6 | 9 | 0.118 |
| d06 | −1.70 | 1 | 0 | 5 | 0.286 |
| **Pooled** | — | **28** | **18** | **30** | **0.538** |

There were 46 eligible braking annotations across levels 2 and 3.

The severity-specific thresholds are stricter than the primary all-level threshold. However, the results vary considerably between drivers.

**Count note:** The severity-specific table reports the level 2–3 LODO results. Its pooled counts are not intended to reproduce the fixed-configuration all-level counts in Section 4. The all-level LODO aggregation and the severity-specific aggregation also use separately selected fold thresholds; small differences in their count totals should therefore not be interpreted as a change in the underlying annotations.

### 6.2 Acceleration — Levels 2 and 3 Only

Only four eligible level 2–3 acceleration annotations were available.

This is insufficient data for a meaningful severity-specific threshold evaluation. No severity-specific threshold is recommended for acceleration.

### 6.3 Sharp Turn — Levels 2 and 3 Only

| Held-out driver | Selected threshold | Found | Missed | Extra | Test F1 |
|---|---:|---:|---:|---:|---:|
| d01 | 1.50 | 2 | 5 | 11 | 0.200 |
| d02 | 1.50 | 1 | 3 | 6 | 0.182 |
| d03 | 1.50 | 0 | 0 | 8 | 0.000 |
| d04 | 1.50 | 0 | 1 | 7 | 0.000 |
| d05 | 2.00 | 0 | 9 | 14 | 0.000 |
| d06 | 1.50 | 0 | 5 | 31 | 0.000 |
| **Pooled** | — | **3** | **23** | **77** | **0.057** |

There were 26 eligible sharp-turn annotations across levels 2 and 3.

The severity-specific results are substantially weaker than the primary all-level results. The limited number of higher-severity annotations, particularly for acceleration and turning, restricts the conclusions that can be drawn from this analysis.

## 7. Aggressive vs Normal Driving

Pooled detected-event rates per eligible driving hour:

| Event | Aggressive | Normal | Rate ratio |
|---|---:|---:|---:|
| Harsh brake | 57.40/hour | 4.99/hour | 11.50× |
| Harsh acceleration | 63.83/hour | 8.31/hour | 7.68× |
| Sharp turn | 67.96/hour | 29.36/hour | 2.31× |

All three event types have higher pooled detected-event rates in aggressive trips.

These rates are detector outputs and may include false positives. They should not be interpreted as verified true-event counts.

## 8. Proposed Thresholds

| Event | First proposed threshold | Final proposed threshold | LODO selection evidence |
|---|---:|---:|---|
| Harsh brake | −1.00 m/s² | **−1.20 m/s²** | −1.20 selected in all 6 folds |
| Harsh acceleration | 0.75 m/s² | **0.80 m/s²** | 0.80 selected in 5 folds; 0.90 in d05 |
| Sharp turn | 1.00 m/s² | **1.00 m/s²** | 1.00 selected in all 6 folds |

The final proposed values are recorded in `configs/events.yaml`.

The finer 0.1 m/s² search refined the first proposed braking and acceleration thresholds:

- Braking changed from −1.00 to −1.20 m/s².
- Acceleration changed from 0.75 to 0.80 m/s².
- Sharp turn remained at 1.00 m/s².

The suggested braking candidate of −1.10 m/s² was included in the search but was not selected.

Other detector settings, including minimum duration, merge gap, and minimum speed, are unchanged.

`lane_weave` remains unchanged.

All thresholds remain **PROPOSED — pending guide approval**.

## 9. Limitations

1. Acceleration and sharp-turn detectors still produce substantial extra detections.
2. UAH severity levels 2 and 3 have relatively few annotations.
3. Only four eligible level 2–3 acceleration annotations were available.
4. The dataset contains six drivers, limiting conclusions about generalization.
5. Event rates depend on detector output and may include false positives.
6. The semantic interpretation of UAH severity levels requires confirmation.

## 10. Conclusion

The proposed thresholds improve braking, acceleration, and sharp-turn F1 compared with the original configuration.

The original thresholds (−3.00 m/s² for braking, 2.50 m/s² for acceleration, and 2.50 m/s² for sharp turns) produced very low detection performance. The proposed configuration improves the fixed-configuration F1 scores to 0.685 for braking, 0.470 for acceleration, and 0.305 for sharp turns.

LODO evaluation provides held-out-driver evidence for the selected values. The finer threshold search refined the first proposed braking threshold from −1.00 to −1.20 m/s² and the acceleration threshold from 0.75 to 0.80 m/s². The sharp-turn threshold remained at 1.00 m/s².

The severity-only analysis shows weaker performance on levels 2 and 3, with insufficient acceleration annotations for a reliable conclusion.

These thresholds remain **PROPOSED — pending guide approval**. They must be reviewed with the project guide and frozen before model evaluation. Any subsequent change requires a new experiment protocol entry.
