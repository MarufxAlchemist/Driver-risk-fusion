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

The `lane_weave` configuration is unchanged.

## 2. Evaluation Method

- Evaluate only valid motion samples with speed at or above 50 km/h.
- Match detected events to logged events within ±1 second.
- Use one-to-one event matching.
- Report found, missed, and extra events.
- Evaluate logged severity levels 1, 2, and 3 separately.
- Use leave-one-driver-out (LODO) evaluation: tune on five drivers and test on the sixth, rotating through all six drivers.
- Test braking and acceleration thresholds in 0.1 m/s² increments around the candidate ranges.
- Keep all selected thresholds proposed until reviewed and approved by the project guide.

## 3. Original-Configuration Baseline

The original guessed thresholds, stored in `configs/events_original.yaml`, produced:

| Event | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 187 | 88 | 112 | 0.652 |
| Harsh acceleration | 102 | 73 | 207 | 0.421 |
| Sharp turn | 89 | 108 | 297 | 0.305 |

These results provide the baseline for comparison with the proposed configuration.

## 4. Proposed-Configuration Baseline

Using the proposed thresholds in `configs/events.yaml`, the fixed-configuration evaluation produced:

| Event | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 159 | 116 | 30 | 0.685 |
| Harsh acceleration | 93 | 82 | 128 | 0.470 |
| Sharp turn | 89 | 108 | 297 | 0.305 |

The proposed configuration improves F1 for braking and acceleration and reduces extra detections for braking.

## 5. LODO Threshold Selection

Thresholds were selected using the training drivers in each fold and evaluated on the held-out driver.

The braking and acceleration candidate grids use 0.1 m/s² increments. The finer search included −1.10 m/s² for braking and 0.80 m/s² for acceleration. The best braking threshold remained −1.20 m/s²; acceleration selected 0.80 m/s² in five folds and 0.90 m/s² in one fold.

| Event | Held-out driver | Selected threshold | Test F1 |
|---|---|---:|---:|
| Brake | d01 | -1.20 | 0.746 |
| Brake | d02 | -1.20 | 0.780 |
| Brake | d03 | -1.20 | 0.615 |
| Brake | d04 | -1.20 | 0.581 |
| Brake | d05 | -1.20 | 0.585 |
| Brake | d06 | -1.20 | 0.800 |
| Acceleration | d01 | 0.80 | 0.000 |
| Acceleration | d02 | 0.80 | 0.549 |
| Acceleration | d03 | 0.80 | 0.444 |
| Acceleration | d04 | 0.80 | 0.440 |
| Acceleration | d05 | 0.90 | 0.303 |
| Acceleration | d06 | 0.80 | 0.447 |
| Sharp turn | d01 | 1.00 | 0.254 |
| Sharp turn | d02 | 1.00 | 0.269 |
| Sharp turn | d03 | 1.00 | 0.275 |
| Sharp turn | d04 | 1.00 | 0.400 |
| Sharp turn | d05 | 1.00 | 0.436 |
| Sharp turn | d06 | 1.00 | 0.282 |

### Pooled LODO Results

| Event | Found | Missed | Extra | Pooled F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 159 | 116 | 30 | 0.685 |
| Harsh acceleration | 83 | 92 | 119 | 0.441 |
| Sharp turn | 89 | 108 | 297 | 0.305 |

The proposed-configuration baseline evaluates one fixed set of thresholds across all trips. LODO instead selects thresholds using five drivers and evaluates the remaining held-out driver. These are different evaluation settings.

Pooled F1 is calculated from the summed found, missed, and extra counts across all six held-out folds.

## 6. LODO Severity-Level Analysis (Levels 2–3 Only)

This analysis considers only logged events with severity levels 2 and 3. Thresholds are tuned on the training drivers and evaluated on the held-out driver in each fold.

### Braking

| Held-out driver | Selected threshold | Found | Missed | Extra | Test F1 |
|---|---:|---:|---:|---:|---:|
| d01 | -1.70 | 11 | 3 | 7 | 0.688 |
| d02 | -1.80 | 8 | 3 | 2 | 0.762 |
| d03 | -1.80 | 2 | 4 | 3 | 0.364 |
| d04 | -1.70 | 5 | 2 | 4 | 0.625 |
| d05 | -1.80 | 1 | 6 | 9 | 0.118 |
| d06 | -1.70 | 1 | 0 | 5 | 0.286 |
| **Pooled** | — | **28** | **18** | **30** | **0.538** |

There were 46 eligible braking annotations across levels 2 and 3.

### Acceleration

Only four eligible level 2–3 acceleration annotations were available. This is insufficient data for a meaningful severity-specific threshold evaluation. No severity-specific threshold is recommended.

### Sharp Turn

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
| Sharp turn | 67.96/hour | 29.36/hour | 2.32× |

All three event types have higher pooled detected-event rates in aggressive trips.

These rates are detector outputs and may include false positives. They should not be interpreted as verified true-event counts.

## 8. Proposed Thresholds

| Event | Proposed threshold | Selection evidence |
|---|---:|---|
| Harsh brake | -1.20 m/s² | Selected in all 6 LODO folds |
| Harsh acceleration | 0.80 m/s² | Selected in 5 of 6 folds; 0.90 in d05 |
| Sharp turn | 1.00 m/s² | Selected in all 6 LODO folds |

The values are recorded in `configs/events.yaml`.

The finer 0.1 m/s² search did not change the proposed braking or acceleration thresholds. The suggested braking candidate of −1.10 m/s² was included in the search but was not selected.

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

The proposed thresholds improve braking and acceleration F1 compared with the original configuration. LODO evaluation provides held-out-driver evidence for the selected values, and the finer threshold search confirms the proposed braking and acceleration choices.

The severity-only analysis shows that performance on levels 2 and 3 is considerably weaker, with insufficient acceleration annotations for a reliable conclusion.

These thresholds remain **PROPOSED — pending guide approval**. They must be reviewed with the guide and frozen before model evaluation. Any subsequent change requires a new experiment protocol entry.
