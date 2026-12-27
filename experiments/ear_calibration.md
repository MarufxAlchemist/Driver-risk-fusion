# Per-Driver EAR Calibration Evaluation (DMD Drowsiness)

- **Branch:** `feat/a-ear-calibration`
- **Script:** `scripts/evaluate_ear_calibration.py`
- **Config:** `configs/vision.yaml` (`ear_threshold: 0.15`, `bimodal_alpha: 0.35`, `min_ashman_d: 4.0`, `max_closed_open_ratio: 0.60`, `max_open_iqr: 0.115`, `max_open_upper_spread: 0.04`)

---

## 1. Session Selection and Evaluation Methodology

- **Session selection:** By default, `scripts/evaluate_ear_calibration.py` loads only DMD drowsiness sessions whose stem contains `"s5"` (`16` cached sessions across `13` drivers; `10` single-session drivers and `3` two-session drivers: `gB/10`, `gF/23`, `gZ/33`). An `--all-sessions` option is available to evaluate all cached sessions, though this local cache contains only those `16` `s5` sessions (`--all-sessions` produces the exact same `16`-session / `13`-driver set).
- **Ground truth:** `eyes_state/open` (`0`) and `eyes_state/close` (`1`) intervals from the OpenLABEL annotations; `opening`, `closing`, `undefined`, and any overlapping open/close frames (`0` frames excluded) are ignored.
- **Full-dataset baseline reference (`thr = 0.15`):** `N = 64,899` labelled finite-EAR frames (`8,826` closed), `Precision = 0.938`, `Recall = 0.948`, **`F1 = 0.9428`** (`0.943`).
- **Zero-leakage chronological splits (20%, 30%, 50%):** For each driver, sessions are sorted chronologically by `(timestamp, stem)` and split at `floor(n_total * enroll_frac)` across the driver's concatenated timeline. Calibration (`calibrate_driver_ear`) sees **only** unlabeled enrollment landmarks/matrices `[0, cut)`. Global (`0.15`) and calibrated thresholds are scored on the **exact same** held-out evaluation frames `[cut, n_total)` (`Frame overlap: 0`).
- **Cross-session split:** For the `3` two-session drivers (`gB/10`, `gF/23`, `gZ/33`), calibration uses Session 1 (unlabeled) and evaluation uses Session 2 (`N = 13,176` labelled frames).

---

## 2. Pooled and Macro F1 Summary

| Setting | Eval Frames (`Closed`) | Global `0.15` Pooled (`P / R / F1`) | Calibrated Pooled (`P / R / F1`) | Pooled `dF1` | Global Macro-F1 (13dr) | Calibrated Macro-F1 (13dr) | Macro `dF1` | Fallbacks |
|---|---:|---|---|---:|---:|---:|---:|---|
| **20% Chronological** | 51,402 (8,244) | `0.947 / 0.945 / 0.9459` | `0.955 / 0.960 / 0.9574` | **`+0.0115`** | `0.9464` | **`0.9561`** | **`+0.0097`** | `1` (`gB/7`) |
| **30% Chronological** | 45,126 (7,326) | `0.954 / 0.939 / 0.9467` | `0.962 / 0.951 / 0.9567` | **`+0.0101`** | `0.9523` | **`0.9599`** | **`+0.0075`** | `1` (`gB/7`) |
| **50% Chronological** | 32,276 (4,970) | `0.942 / 0.942 / 0.9421` | `0.953 / 0.938 / 0.9454` | **`+0.0033`** | `0.9498` | `0.9491` | `-0.0007` | `1` (`gB/7`) |
| **Cross-Session (3dr)** | 13,176 (1,793) | `0.902 / 0.968 / 0.9335` | `0.911 / 0.951 / 0.9310` | `-0.0026` | -- | -- | -- | `0` |

*(Macro-F1 is computed across all 13 drivers in the chronological splits; it is omitted in the 3-driver cross-session table because the script reports pooled metrics there.)*

---

## 3. Per-Driver Results: 20% Enrollment / 80% Evaluation (`N = 51,402`)

| Driver | `EnrF / Valid` | `EvF / Clos` | Cal Thr | Method (`Reason`) | Global `0.15` F1 | Calibrated F1 | `dF1` |
|---|---:|---:|---:|---|---:|---:|---:|
| `gA/1` | 1096 / 1038 | 3363 / 643 | 0.149 | `open_baseline` (`ok`) | 0.994 | 0.994 | +0.000 |
| `gA/5` | 1057 / 1057 | 2792 / 491 | 0.128 | `bimodal_weighted` (`ok`) | 0.988 | 0.974 | -0.014 |
| `gB/10` | 2294 / 2205 | 7106 / 1458 | 0.122 | `bimodal_weighted` (`ok`) | 0.974 | 0.968 | -0.006 |
| `gB/6` | 1082 / 1025 | 3042 / 176 | 0.203 | `open_baseline` (`ok`) | 0.974 | 0.983 | +0.009 |
| `gB/7` | 1081 / 1073 | 2866 / 546 | 0.150 | `global_default` (`ambiguous_distribution`) | 0.772 | 0.772 | +0.000 |
| `gB/9` | 1058 / 1058 | 3112 / 600 | 0.155 | `bimodal_weighted` (`ok`) | 0.999 | 0.998 | -0.001 |
| `gC/13` | 1076 / 1007 | 3354 / 165 | 0.173 | `bimodal_weighted` (`ok`) | 0.954 | 0.948 | -0.005 |
| `gC/14` | 1115 / 1008 | 3542 / 477 | 0.159 | `open_baseline` (`ok`) | 1.000 | 1.000 | +0.000 |
| **`gE/29`** | 1072 / 1064 | 2818 / 932 | 0.179 | `open_baseline` (`ok`) | **0.857** | **0.973** | **+0.116** |
| `gF/23` | 2383 / 2375 | 7121 / 894 | 0.161 | `bimodal_weighted` (`ok`) | 0.972 | 0.979 | +0.007 |
| `gZ/33` | 2205 / 2205 | 7342 / 1073 | 0.151 | `bimodal_weighted` (`ok`) | 0.941 | 0.940 | -0.000 |
| `gZ/36` | 1082 / 1067 | 2500 / 373 | 0.165 | `open_baseline` (`ok`) | 0.958 | 0.959 | +0.001 |
| `gZ/37` | 1040 / 1040 | 2444 / 416 | 0.130 | `open_baseline` (`ok`) | 0.922 | 0.941 | +0.019 |

---

## 4. Per-Driver Results: 30% Enrollment / 70% Evaluation (`N = 45,126`)

| Driver | `EnrF / Valid` | `EvF / Clos` | Cal Thr | Method (`Reason`) | Global `0.15` F1 | Calibrated F1 | `dF1` |
|---|---:|---:|---:|---|---:|---:|---:|
| `gA/1` | 1644 / 1586 | 2989 / 591 | 0.148 | `open_baseline` (`ok`) | 0.993 | 0.994 | +0.001 |
| `gA/5` | 1586 / 1586 | 2440 / 455 | 0.128 | `bimodal_weighted` (`ok`) | 0.987 | 0.972 | -0.015 |
| `gB/10` | 3441 / 3352 | 6191 / 1135 | 0.119 | `bimodal_weighted` (`ok`) | 0.967 | 0.964 | -0.004 |
| `gB/6` | 1623 / 1566 | 2606 / 157 | 0.199 | `open_baseline` (`ok`) | 0.970 | 0.981 | +0.010 |
| `gB/7` | 1621 / 1613 | 2588 / 539 | 0.150 | `global_default` (`ambiguous_distribution`) | 0.828 | 0.828 | +0.000 |
| `gB/9` | 1587 / 1587 | 2748 / 477 | 0.139 | `bimodal_weighted` (`ok`) | 0.999 | 1.000 | +0.001 |
| `gC/13` | 1614 / 1545 | 2915 / 153 | 0.164 | `bimodal_weighted` (`ok`) | 0.987 | 0.987 | +0.000 |
| `gC/14` | 1672 / 1565 | 3024 / 477 | 0.149 | `open_baseline` (`ok`) | 1.000 | 1.000 | +0.000 |
| **`gE/29`** | 1608 / 1600 | 2512 / 886 | 0.175 | `open_baseline` (`ok`) | **0.857** | **0.965** | **+0.108** |
| `gF/23` | 3574 / 3561 | 6248 / 775 | 0.139 | `bimodal_weighted` (`ok`) | 0.967 | 0.962 | -0.006 |
| `gZ/33` | 3307 / 3307 | 6461 / 909 | 0.149 | `bimodal_weighted` (`ok`) | 0.930 | 0.931 | +0.000 |
| `gZ/36` | 1624 / 1609 | 2241 / 356 | 0.163 | `open_baseline` (`ok`) | 0.956 | 0.957 | +0.001 |
| `gZ/37` | 1561 / 1561 | 2163 / 416 | 0.128 | `bimodal_weighted` (`ok`) | 0.938 | 0.939 | +0.000 |

---

## 5. Per-Driver Results: 50% Enrollment / 50% Evaluation (`N = 32,276`)

| Driver | `EnrF / Valid` | `EvF / Clos` | Cal Thr | Method (`Reason`) | Global `0.15` F1 | Calibrated F1 | `dF1` |
|---|---:|---:|---:|---|---:|---:|---:|
| `gA/1` | 2740 / 2682 | 2149 / 403 | 0.118 | `bimodal_weighted` (`ok`) | 0.990 | 0.990 | -0.000 |
| `gA/5` | 2643 / 2643 | 1767 / 296 | 0.127 | `bimodal_weighted` (`ok`) | 0.979 | 0.958 | -0.022 |
| `gB/10` | 5736 / 5646 | 4466 / 719 | 0.125 | `bimodal_weighted` (`ok`) | 0.952 | 0.947 | -0.005 |
| `gB/6` | 2705 / 2599 | 1884 / 90 | 0.198 | `open_baseline` (`ok`) | 1.000 | 1.000 | +0.000 |
| `gB/7` | 2702 / 2694 | 1901 / 306 | 0.150 | `global_default` (`ambiguous_distribution`) | 0.860 | 0.860 | +0.000 |
| `gB/9` | 2646 / 2646 | 1915 / 361 | 0.134 | `bimodal_weighted` (`ok`) | 1.000 | 1.000 | +0.000 |
| `gC/13` | 2690 / 2621 | 2062 / 106 | 0.148 | `bimodal_weighted` (`ok`) | 0.981 | 0.981 | +0.000 |
| `gC/14` | 2788 / 2681 | 2078 / 332 | 0.135 | `bimodal_weighted` (`ok`) | 1.000 | 1.000 | +0.000 |
| **`gE/29`** | 2681 / 2673 | 1789 / 665 | 0.166 | `open_baseline` (`ok`) | **0.880** | **0.948** | **+0.067** |
| `gF/23` | 5957 / 5937 | 4466 / 562 | 0.131 | `bimodal_weighted` (`ok`) | 0.957 | 0.943 | -0.015 |
| `gZ/33` | 5512 / 5512 | 4541 / 642 | 0.149 | `bimodal_weighted` (`ok`) | 0.907 | 0.907 | +0.000 |
| `gZ/36` | 2707 / 2692 | 1651 / 252 | 0.144 | `bimodal_weighted` (`ok`) | 0.947 | 0.945 | -0.002 |
| `gZ/37` | 2602 / 2602 | 1607 / 236 | 0.117 | `bimodal_weighted` (`ok`) | 0.893 | 0.860 | -0.033 |

---

## 6. Per-Driver Results: Cross-Session Evaluation (`N = 13,176`)

Enroll on Session 1 (unlabeled), evaluate on Session 2 for the 3 two-session drivers:

| Driver | `EnrF / Valid` | `EvF / Clos` | Cal Thr | Method (`Reason`) | Global `0.15` F1 | Calibrated F1 | `dF1` |
|---|---:|---:|---:|---|---:|---:|---:|
| `gB/10` | 6055 / 5965 | 4243 / 614 | 0.125 | `bimodal_weighted` (`ok`) | 0.945 | 0.950 | +0.006 |
| `gF/23` | 6172 / 6152 | 4306 / 537 | 0.131 | `bimodal_weighted` (`ok`) | 0.955 | 0.940 | -0.015 |
| `gZ/33` | 5407 / 5407 | 4627 / 642 | 0.149 | `bimodal_weighted` (`ok`) | 0.907 | 0.907 | +0.000 |
| **POOLED** | -- | 13,176 / 1,793 | -- | `3 driver_calibrated / 0 fallback` | **0.9335** | **0.9310** | **-0.0026** |

---

## 7. Key Observations & Limitations

1. **Where the gain comes from:** Most of the pooled F1 improvement comes from **`gE/29`** (`0.857 -> 0.973` at 20%, `0.857 -> 0.965` at 30%, `0.880 -> 0.948` at 50%), whose closed-eye EAR sits higher than `0.15`.
2. **`gB/7` fallback behavior:** Across all three chronological splits (`20%`, `30%`, `50%`), `gB/7` has an ambiguous/noisy enrollment distribution (weak Otsu separation `Ashman's D < 4.0` and wide spread `IQR > 0.115` / `upper_spread > 0.04`), so calibration safely falls back to **`global_default` (`0.150`)** with `reason = "ambiguous_distribution"` (`dF1 = 0.000`).
3. **50% chronological & cross-session trade-offs:** With `bimodal_alpha = 0.35`, drivers whose closed-eye median sits near `0.03-0.05` (`gA/5`, `gF/23`, `gZ/37`) receive lower thresholds (`0.117-0.131`), trading recall on partial closures (`-0.015` to `-0.033` F1). Cross-session performance does not consistently improve (`3` drivers): `gB/10` improves (`0.945 -> 0.950`, `+0.006`), `gZ/33` matches `0.15` (`0.907 -> 0.907`, `+0.000`), and `gF/23` regresses (`0.955 -> 0.940`, `-0.015`), leaving cross-session pooled F1 at `0.9310` vs `0.9335` (`-0.0026`).
4. **Validation scope:** `max_open_iqr: 0.115` and `max_open_upper_spread: 0.04` were chosen using these 13 DMD `s5` drivers and have not yet been validated on independent datasets or own recordings.

---

## 8. All Cached Sessions (Drowsiness + Distraction)

Added at review (2026-12-27) with `--all-sessions` on the full cache: 65 sessions, 14 drivers. Enrollment now also includes distraction sessions, which have no eye-state labels, so the scored frames differ from sections 2-6 and the two sets of numbers must not be compared directly.

| Setting | Eval Frames (`Closed`) | Global `0.15` Pooled F1 | Calibrated Pooled F1 | Pooled `dF1` | Global Macro-F1 | Calibrated Macro-F1 | Macro `dF1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20% Chronological (13 scored drivers) | 56,824 (7,801) | 0.9426 | 0.9465 | +0.0039 | 0.9447 | 0.9321 | -0.0126 |
| 30% Chronological (12 scored drivers) | 55,856 (7,633) | 0.9422 | 0.9441 | +0.0020 | 0.9432 | 0.9287 | -0.0145 |
| 50% Chronological (12 scored drivers) | 55,783 (7,633) | 0.9422 | 0.9487 | +0.0065 | 0.9432 | 0.9399 | -0.0033 |
| Cross-Session (`gE/29`, `gZ/36` only) | 6,924 (1,326) | 0.8914 | 0.9614 | +0.0700 | -- | -- | -- |

- The pooled score still improves slightly, again because of `gE/29` (`0.861 -> 0.961` at 30%), but the average per driver gets worse.
- The largest loss is `gC/13` (`0.954 -> 0.755` at 30%): its threshold rises to `0.207` and precision falls from `0.912` to `0.607`. `gB/6` (`0.974 -> 0.931`) and `gB/7` (`0.750 -> 0.719`) also lose. `gB/7` passes the reliability check here and is calibrated instead of falling back.
- The threshold therefore depends on what the driver does during enrollment. Before it is used in the app, the enrollment activity should be fixed and tested.
