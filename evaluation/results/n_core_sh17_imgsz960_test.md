# Evaluation: n_core_sh17_imgsz960 on the test split

- Dataset version: `3814ce79ab72` (profile `core_sh17`)
- Images: 200
- Weights SHA256: `265e5fa487a3cc59ba89e7a0b57703838cc6e05c8e93e2a2466fd6875a116fdd`
- Settings: {"imgsz": 960, "batch": 16, "conf": 0.001, "iou": 0.6}
- Evaluated at: 2026-11-28T12:35:01+00:00

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 1188 | 0.934 | 0.866 | 0.907 | 0.708 |
| person | 481 | 0.975 | 0.923 | 0.972 | 0.803 |
| helmet | 294 | 0.972 | 0.829 | 0.914 | 0.730 |
| vest | 340 | 0.969 | 0.918 | 0.952 | 0.770 |
| forklift | 73 | 0.819 | 0.795 | 0.789 | 0.528 |

Speed per image on `0` (not a deployment benchmark): preprocess 3.0 ms, inference 7.9 ms, postprocess 2.0 ms.

Small classes have few instances, so their numbers are noisy.
