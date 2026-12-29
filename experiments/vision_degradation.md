# Vision Degradation Evaluation (P3-A2)

- **Branch:** `feat/a-degrade-vision`
- **Module:** `src/driverisk/evaluation/degrade_vision.py`
- **Pipeline:** `src/driverisk/data/dmd_trips.py` (`build_dmd_trip`, `process_dataset`) / `scripts/process_dmd.py`
- **Dataset:** 16 cached DMD drowsiness (`s5`) sessions across 13 drivers
- **Seeds evaluated:** [0, 1, 2] (`ear_threshold = 0.15`)

---

## 1. Methodology & Aggregation

- **Session-specific seeds (`zlib.crc32`):** Each session derives a deterministic seed `(base_seed + zlib.crc32(session.stem)) & 0xFFFFFFFF`, and occlusion, jitter, and low-light dropout use independent RNG streams. Using session-specific seeds prevents all 16 sessions from dropping the exact same relative frame indices or contiguous window.
- **Frame-level dropout vs. step-level `FaceVis`:** Occlusion (`occlude_landmarks`) is applied at the **frame level** (~29.76 fps), whereas `FaceVis` is the mean of `v_face_visible` at the **10 Hz (`0.1 s`) step level** (~3 frames per step). A 10 Hz step remains visible (`v_face_visible = 1.0`) if at least one of its ~3 frames has a valid face detection, so random frame drops reduce step-level `FaceVis` as ~`1 - p^3` while contiguous occlusion removes whole step blocks linearly.
- **Multi-seed aggregation:** For each degraded condition, metrics are pooled over all 16 sessions per seed (`seed in {0, 1, 2}`), and we report the **mean** and **[min, max] range** across seeds. `dVis` and `dF1` compare the multi-seed mean against the deterministic clean baseline.

---

## 2. Results Across Seeds (Mean and [Min, Max] Range)

| Condition | Parameters | `FaceVis` mean [min, max] | `dVis` | `MaskV` mean | `F1` mean [min, max] | `dF1` |
|---|---|---|---:|---:|---|---:|
| **clean** | none | 0.9982 | +0.0000 | 0.9978 | 0.9394 | +0.0000 |
| **occlusion_rand_10** | `fraction=0.10, contiguous=False` | 0.9971 [0.9969, 0.9974] | -0.0010 | 0.9694 | 0.9384 [0.9377, 0.9388] | -0.0010 |
| **occlusion_rand_25** | `fraction=0.25, contiguous=False` | 0.9812 [0.9807, 0.9816] | -0.0170 | 0.8445 | 0.9297 [0.9295, 0.9299] | -0.0097 |
| **occlusion_rand_50** | `fraction=0.50, contiguous=False` | 0.8697 [0.8683, 0.8708] | -0.1285 | 0.5047 | 0.8707 [0.8696, 0.8725] | -0.0687 |
| **occlusion_cont_10** | `fraction=0.10, contiguous=True` | 0.8989 [0.8986, 0.8996] | -0.0993 | 0.8983 | 0.8973 [0.8919, 0.9067] | -0.0421 |
| **occlusion_cont_25** | `fraction=0.25, contiguous=True` | 0.7489 [0.7486, 0.7495] | -0.2492 | 0.7484 | 0.8096 [0.8036, 0.8181] | -0.1298 |
| **occlusion_cont_50** | `fraction=0.50, contiguous=True` | 0.4990 [0.4985, 0.4997] | -0.4992 | 0.4985 | 0.5894 [0.5809, 0.5962] | -0.3500 |
| **jitter_0.0005** | `sigma=0.0005` | 0.9982 [0.9982, 0.9982] | +0.0000 | 0.9978 | 0.9376 [0.9373, 0.9382] | -0.0018 |
| **jitter_0.001** | `sigma=0.001` | 0.9982 [0.9982, 0.9982] | +0.0000 | 0.9978 | 0.9252 [0.9238, 0.9266] | -0.0143 |
| **jitter_0.002** | `sigma=0.002` | 0.9982 [0.9982, 0.9982] | +0.0000 | 0.9978 | 0.8408 [0.8395, 0.8429] | -0.0986 |
| **jitter_0.005 (ref)** | `sigma=0.005` (high-noise ref) | 0.9982 [0.9982, 0.9982] | +0.0000 | 0.9978 | 0.0004 [0.0000, 0.0006] | -0.9390 |
| **jitter_0.015 (ref)** | `sigma=0.015` (high-noise ref) | 0.9982 [0.9982, 0.9982] | +0.0000 | 0.9978 | 0.0000 [0.0000, 0.0000] | -0.9394 |
| **low_light_mild** | `drop=0.05, conf_scale=0.75` | 0.9980 [0.9979, 0.9980] | -0.0002 | 0.9886 | 0.9386 [0.9379, 0.9395] | -0.0008 |
| **low_light_med** | `drop=0.15, conf_scale=0.55` | 0.9946 [0.9943, 0.9951] | -0.0036 | 0.6159 | 0.9375 [0.9368, 0.9386] | -0.0019 |
| **low_light_sev** | `drop=0.30, conf_scale=0.35` | 0.9700 [0.9696, 0.9702] | -0.0282 | 0.0000 | 0.9240 [0.9200, 0.9272] | -0.0154 |

---

## 3. Key Observations

- **Random vs. contiguous occlusion:** Random frame drops of `10%`, `25%`, and `50%` leave at least one valid frame in most 0.1 s steps (`FaceVis` ~`0.9965 / 0.9799 / 0.8712`), whereas contiguous occlusion removes entire step blocks linearly (`0.8986 / 0.7486 / 0.4985`).
- **Landmark jitter behavior:**
  - Normalized eye width is approximately `0.033` (~3.3% of image width) and closed eyelid height is ~`0.001-0.002`. Calibrated jitter (`sigma = 0.0005, 0.001, 0.002`) produces a smooth F1 drop while `FaceVis` stays at `0.9982`.
  - Jitter **does not change head pose** (`v_head_yaw`, `v_head_pitch`, `v_head_roll`), because head pose is computed from the 4x4 face-to-camera transform `matrices`, which `jitter_landmarks()` does not perturb.
  - At high jitter (`sigma = 0.015`, ~45% of eye width, kept for reference), noise exceeds eye dimensions and creates **out-of-range EAR values (`> 1.0`)** beyond the contract `[0.0, 1.0]` bounds.
- **Low-light proxy:** `MaskV` drops sharply once `conf_scale` pushes `v_face_conf` below `FACE_CONF_MIN = 0.5`, signaling downstream fusion models to mask the camera stream while `FaceVis` and raw `v_eye_closed` F1 degrade gradually.
