# Vision Degradation Evaluation (P3-A2)

- **Branch:** `feat/a-degrade-vision`
- **Module:** `src/driverisk/evaluation/degrade_vision.py`
- **Pipeline:** `src/driverisk/data/dmd_trips.py` (`build_dmd_trip`, `process_dataset`) / `scripts/process_dmd.py`
- **Dataset:** 16 cached DMD drowsiness (`s5`) sessions across 13 drivers (`seed = 42`, `ear_threshold = 0.15`)

---

## 1. Evaluation Setup

- Each degradation condition is applied in memory via `dmd_trips.build_dmd_trip(..., degradation=...)` without modifying `data/`.
- **Frame-level dropout vs. step-level `FaceVis`:** Occlusion (`occlude_landmarks`) is applied at the **frame level** (~29.76 fps), whereas `FaceVis` is the mean of `v_face_visible` at the **10 Hz (`0.1 s`) step level** (~3 frames per step). A 10 Hz step remains visible (`v_face_visible = 1.0`) if at least one of its ~3 frames has a valid face detection, so random frame drops reduce step-level `FaceVis` as approximately $1 - p^3$ while contiguous occlusion removes whole step blocks linearly.
- **Valid-mask share (`MaskV`):** mean of `mask_v` (`(v_face_visible == 1.0) & (v_face_conf >= 0.5)`).
- **Eye-closed F1:** `v_eye_closed == 1.0` compared against 10 Hz step ground-truth derived from `eyes_state/close` and `eyes_state/open` annotations (missing/occluded steps cannot detect closure and count as `0`).

---

## 2. Results Across All Degradation Types

| Condition | Parameters (`seed=42`) | `FaceVis` | `dVis` | `MaskV` | `Prec` | `Rec` | `F1` | `dF1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **clean** | none | 0.9982 | +0.0000 | 0.9978 | 0.934 | 0.945 | 0.9394 | +0.0000 |
| **occlusion_rand_10** | `fraction=0.10, contiguous=False` (frame-level) | 0.9967 | -0.0015 | 0.9705 | 0.933 | 0.944 | 0.9385 | -0.0009 |
| **occlusion_rand_25** | `fraction=0.25, contiguous=False` (frame-level) | 0.9800 | -0.0182 | 0.8431 | 0.934 | 0.930 | 0.9324 | -0.0070 |
| **occlusion_rand_50** | `fraction=0.50, contiguous=False` (frame-level) | 0.8715 | -0.1267 | 0.5041 | 0.930 | 0.832 | 0.8785 | -0.0609 |
| **occlusion_cont_10** | `fraction=0.10, contiguous=True` (frame-level) | 0.8986 | -0.0996 | 0.8980 | 0.941 | 0.924 | 0.9324 | -0.0070 |
| **occlusion_cont_25** | `fraction=0.25, contiguous=True` (frame-level) | 0.7486 | -0.2495 | 0.7479 | 0.951 | 0.856 | 0.9007 | -0.0387 |
| **occlusion_cont_50** | `fraction=0.50, contiguous=True` (frame-level) | 0.4985 | -0.4996 | 0.4981 | 0.955 | 0.556 | 0.7024 | -0.2370 |
| **jitter_0.0005** | `sigma=0.0005` (calibrated) | 0.9982 | +0.0000 | 0.9978 | 0.937 | 0.937 | 0.9368 | -0.0026 |
| **jitter_0.001** | `sigma=0.001` (calibrated) | 0.9982 | +0.0000 | 0.9978 | 0.947 | 0.907 | 0.9269 | -0.0125 |
| **jitter_0.002** | `sigma=0.002` (calibrated) | 0.9982 | +0.0000 | 0.9978 | 0.982 | 0.736 | 0.8410 | -0.0984 |
| **jitter_0.005** *(ref)* | `sigma=0.005` (initial high-noise ref) | 0.9982 | +0.0000 | 0.9978 | 1.000 | 0.001 | 0.0013 | -0.9381 |
| **jitter_0.015** *(ref)* | `sigma=0.015` (initial high-noise ref) | 0.9982 | +0.0000 | 0.9978 | nan | 0.000 | 0.0000 | -0.9394 |
| **low_light_mild** | `drop=0.05, conf_scale=0.75` | 0.9979 | -0.0003 | 0.9885 | 0.933 | 0.945 | 0.9390 | -0.0004 |
| **low_light_med** | `drop=0.15, conf_scale=0.55` | 0.9942 | -0.0039 | 0.6160 | 0.932 | 0.941 | 0.9366 | -0.0028 |
| **low_light_sev** | `drop=0.30, conf_scale=0.35` | 0.9672 | -0.0310 | 0.0000 | 0.931 | 0.912 | 0.9213 | -0.0181 |

---

## 3. Key Observations

- **Random vs. contiguous occlusion (frame-level vs. step-level):** Frame-level random drops of `10%`, `25%`, and `50%` reduce step-level `FaceVis` to `0.9967`, `0.9800`, and `0.8715` (consistent with $1 - p^3$ when ~3 frames fall in each 0.1 s step, so a step stays visible whenever at least 1 frame survives). Contiguous occlusion drops one continuous block of frames, reducing step-level `FaceVis` linearly (`0.8986`, `0.7486`, `0.4985`) and `F1` (`0.9324`, `0.9007`, `0.7024`).
- **Landmark jitter relative to eye scale:** In normalized `[0, 1]` image coordinates, eye width is approximately **`0.033`** (~3.3% of image width) and closed eyelid separation is `~0.001-0.002`. Landmark noise must be interpreted relative to this small dimension:
  - Calibrated sub-pixel noise (`sigma = 0.0005, 0.001, 0.002`, ~1.5%-6% of eye width) produces a smooth degradation curve (`F1: 0.9368 -> 0.9269 -> 0.8410`) while `FaceVis` remains `0.9982`.
  - Larger noise (`sigma = 0.005, 0.015`, ~15%-45% of eye width, kept for reference) adds Euclidean distance between nearly coincident closed-eye lid points, inflating closed-eye EAR above `0.15` (`F1: 0.0013` and `0.0000`).
- **Low-light proxy:** `MaskV` drops sharply once `conf_scale` pushes `v_face_conf` below `FACE_CONF_MIN = 0.5` (`0.9885 -> 0.6160 -> 0.0000`), signaling downstream fusion models to down-weight or mask the camera modality while `FaceVis` (`0.9979 -> 0.9672`) and raw `v_eye_closed` F1 (`0.9390 -> 0.9213`) degrade gradually with `drop_fraction`.
