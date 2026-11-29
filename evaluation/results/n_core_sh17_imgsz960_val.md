# Evaluation: n_core_sh17_imgsz960 on the val split

- Dataset version: `3814ce79ab72` (profile `core_sh17`)
- Images: 160
- Weights SHA256: `265e5fa487a3cc59ba89e7a0b57703838cc6e05c8e93e2a2466fd6875a116fdd`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-11-28T12:34:48+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 887 | 0.961 | 0.888 | 0.943 | 0.744 |
| person | 338 | 0.979 | 0.947 | 0.980 | 0.843 |
| helmet | 236 | 0.952 | 0.845 | 0.907 | 0.752 |
| vest | 254 | 0.979 | 0.913 | 0.969 | 0.803 |
| forklift | 59 | 0.932 | 0.847 | 0.914 | 0.578 |

Speed per image on `0` (not a deployment benchmark): preprocess 3.4 ms, inference 8.5 ms, postprocess 1.5 ms.

Small classes have few instances, so their numbers are noisy.
