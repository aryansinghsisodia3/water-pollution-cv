# Evaluation results

## Debris detection - debris test (class-agnostic, IoU 0.5)

| Mode | mAP@0.5 | mAP@0.5:0.95 | best-F1 conf | Precision | Recall | F1 | TP | FP | FN | Detector FPS | Pipeline FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| classical | 0.185 | 0.046 | 0.98 | 0.537 | 0.220 | 0.312 | 51 | 44 | 181 | 3.0 | 2.5 |
| yolo | 0.895 | 0.591 | 0.54 | 0.915 | 0.836 | 0.874 | 194 | 18 | 38 | 53.5 | 10.2 |
| hybrid | 0.892 | 0.587 | 0.59 | 0.923 | 0.828 | 0.873 | 192 | 16 | 40 | 2.9 | 2.4 |
| classical (no preprocessing) | 0.183 | 0.051 | 0.88 | 0.424 | 0.228 | 0.297 | 53 | 72 | 179 | 3.1 | 2.8 |
| classical (no SVM) | 0.003 | 0.001 | 0.74 | 0.009 | 0.172 | 0.016 | 40 | 4603 | 192 | 11.4 | 6.0 |

Precision / recall / F1 are reported at each mode's best-F1 confidence threshold (at a fixed threshold of 0.35: classical F1=0.166, yolo F1=0.845, hybrid F1=0.845, classical (no preprocessing) F1=0.196, classical (no SVM) F1=0.014).

## Debris detection - debris_tudgv (unseen, 150 imgs) (class-agnostic, IoU 0.5)

| Mode | mAP@0.5 | mAP@0.5:0.95 | best-F1 conf | Precision | Recall | F1 | TP | FP | FN | Detector FPS | Pipeline FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| classical | 0.089 | 0.036 | 0.70 | 0.222 | 0.166 | 0.190 | 140 | 492 | 703 | 3.9 | 3.0 |
| yolo | 0.292 | 0.133 | 0.10 | 0.440 | 0.378 | 0.407 | 319 | 406 | 524 | 58.1 | 10.4 |
| hybrid | 0.309 | 0.138 | 0.10 | 0.431 | 0.394 | 0.412 | 332 | 438 | 511 | 3.6 | 2.8 |

Precision / recall / F1 are reported at each mode's best-F1 confidence threshold (at a fixed threshold of 0.35: classical F1=0.165, yolo F1=0.371, hybrid F1=0.375).

## Oil / algae segmentation

| Dataset | Images | Oil IoU | Oil P | Oil R | Algae IoU | Algae P | Algae R | mIoU |
|---|---|---|---|---|---|---|---|---|
| synthetic | 60 | 0.235 | 0.459 | 0.325 | 0.118 | 0.129 | 0.593 | 0.177 |
| synthetic (no preprocessing) | 60 | 0.235 | 0.439 | 0.335 | 0.125 | 0.132 | 0.701 | 0.180 |
| synthetic (no mirror shoreline) | 60 | 0.234 | 0.472 | 0.316 | 0.062 | 0.066 | 0.485 | 0.148 |
| synthetic (shoreline cut only, no reflection test) | 60 | 0.235 | 0.459 | 0.324 | 0.077 | 0.079 | 0.752 | 0.156 |

## False oil / algae on clean water

Debris test images contain no oil or algae, so every flagged pixel is a false positive.

| Dataset | Images | Mean false oil % | Mean false algae % | Images with > 5 % false algae |
|---|---|---|---|---|
| debris test | 63 | 3.64 | 6.76 | 15 |
| debris test (no mirror shoreline) | 63 | 3.81 | 15.09 | 26 |
| debris test (shoreline cut only, no reflection test) | 63 | 3.62 | 17.51 | 34 |
