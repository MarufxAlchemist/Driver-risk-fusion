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
## 3. Original-Configuration Baseline

Before tuning, the original guessed thresholds produced:

| Event | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 8 | 267 | 3 | 0.056 |
| Harsh acceleration | 0 | 175 | 0 | 0.000 |
| Sharp turn | 0 | 197 | 20 | 0.000 |

These results establish the baseline before threshold tuning.
## 4. Updated-Configuration Baseline

| Event | Found | Missed | Extra | F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 187 | 88 | 112 | 0.652 |
| Harsh acceleration | 102 | 73 | 207 | 0.421 |
| Sharp turn | 89 | 108 | 297 | 0.305 |

These results use the proposed thresholds in `configs/events.yaml`.

## 5. LODO Threshold Selection

| Event | Held-out driver | Selected threshold | Test F1 |
|---|---|---:|---:|
| Brake | d01 | -1.00 | 0.709 |
| Brake | d02 | -1.00 | 0.691 |
| Brake | d03 | -1.00 | 0.598 |
| Brake | d04 | -1.25 | 0.491 |
| Brake | d05 | -1.00 | 0.489 |
| Brake | d06 | -1.25 | 0.703 |
| Acceleration | All six | 0.75 | 0.000–0.480 |
| Sharp turn | All six | 1.00 | 0.254–0.436 |

### Pooled LODO Results

| Event | Found | Missed | Extra | Pooled F1 |
|---|---:|---:|---:|---:|
| Harsh brake | 161 | 114 | 85 | 0.617 |
| Harsh acceleration | 102 | 73 | 207 | 0.421 |
| Sharp turn | 89 | 108 | 297 | 0.305 |
The updated-configuration baseline evaluates one fixed set of proposed
thresholds across all 40 trips. LODO results instead use thresholds selected
on five drivers and evaluate the remaining held-out driver. Therefore, these
results represent different evaluation settings and should not be treated
as a direct like-for-like comparison.
Pooled F1 is calculated from the summed found, missed, and extra counts across all six held-out folds.

## 6. Severity-Level Analysis

### Braking

| Level | Found | Missed | Total |
|---|---:|---:|---:|
| 1 | 132 | 97 | 229 |
| 2 | 26 | 15 | 41 |
| 3 | 3 | 2 | 5 |

### Acceleration

| Level | Found | Missed | Total |
|---|---:|---:|---:|
| 1 | 101 | 70 | 171 |
| 2 | 1 | 3 | 4 |
| 3 | 0 | 0 | 0 |

### Sharp Turn

| Level | Found | Missed | Total |
|---|---:|---:|---:|
| 1 | 79 | 92 | 171 |
| 2 | 10 | 16 | 26 |
| 3 | 0 | 0 | 0 |

Most UAH annotations are level 1. Levels 2 and 3 are sparse, particularly for acceleration and turning.

Therefore, all three levels are retained in the primary evaluation. Levels 2–3 may be examined as a stricter severity subset, but their suitability as the final definition of harsh events requires confirmation with the project guide.

## 7. Aggressive vs Normal Driving

Pooled detected-event rates per eligible driving hour:

| Event | Aggressive | Normal | Rate ratio |
|---|---:|---:|---:|
| Harsh brake | 72.09/hour | 10.80/hour | 6.68× |
| Harsh acceleration | 94.13/hour | 14.40/hour | 6.54× |
| Sharp turn | 67.96/hour | 29.36/hour | 2.32× |

All three event types have higher pooled detected-event rates in aggressive trips.

However, sharp turns are not consistently higher for every individual driver. Driver d02 has a higher normal-trip turn rate. These rates are detector outputs and should not be interpreted as verified true-event counts.

## 8. Proposed Thresholds

| Event | Proposed threshold | Selection evidence |
|---|---:|---|
| Harsh brake | -1.00 m/s² | Selected in 4 of 6 folds |
| Harsh acceleration | 0.75 m/s² | Selected in all 6 folds |
| Sharp turn | 1.00 m/s² | Selected in all 6 folds |

The values are recorded in `configs/events.yaml`.

Other detector settings, including minimum duration, merge gap, and minimum speed, are unchanged.

`lane_weave` remains unchanged.

## 9. Limitations

1. Acceleration and sharp-turn detectors produce substantial extra detections.
2. UAH severity levels 2 and 3 have relatively few annotations.
3. The dataset contains six drivers, limiting conclusions about generalization.
4. Event rates depend on detector output and may include false positives.
5. The semantic interpretation of UAH severity levels requires confirmation.

## 10. Conclusion

The proposed thresholds improve the detector compared with the original guessed configuration. LODO evaluation provides held-out-driver evidence for the selected values.

These thresholds remain **PROPOSED — pending guide approval**. They must be reviewed with the guide and frozen before model evaluation. Any subsequent change requires a new experiment protocol entry.
