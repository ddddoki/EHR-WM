# D6 matched CPU pilot

Fold 0, seed 1203. All three arms used the same P0 initialization, main batches, 35-epoch budget and validation NLL for checkpoint selection. Both auxiliary losses used weight 0.10. Thresholds were cross-calibrated at 10 false alarms per 100 at-risk patient-days with six-hour alert suppression.

Evaluated 9583 patients and 2187 events. The single-fold, single-seed estimates are exploratory.

| Arm | Early detections (at least 2 h) | All detected events | False alarms per 100 patient-days |
|---|---:|---:|---:|
| B | 87 | 269 | 9.968 |
| old_D | 84 | 252 | 9.998 |
| new_D | 77 | 260 | 9.938 |

B uses the original competing-risk loss. Old D adds the pairwise ranking loss. New D adds a smooth threshold-based penalty for missed positive alerts and false positive alerts. The aggregate JSON includes paired patient bootstrap intervals for the differences.
