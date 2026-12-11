# Offline analyses after the external audit (7 Nov 2026)

**Status:** exploratory findings for future work. Nothing here has been added to the manuscript.
**Prompted by:** the external audit (`Trust_Versus_Danger_Paper_Audit_Context.md`, Issues 1 and 5.4, Sec. 4.11 and 6.3).
**Code state:** repository at commit `f9b85ff` plus uncommitted manuscript edits; no model was retrained and no detector was re-run.

---

## 1. What was asked

The audit raised three questions that existing results could answer without the datasets:

1. **Issue 1 (critical):** Does keeping trust and danger apart actually flag missed hazards better than a fused score, or than either axis alone?
2. **Sec. 5.4:** Is the pooled AUROC of 0.739 partly an artefact of ranking whole weather conditions rather than detecting failures *within* a condition?
3. **Sec. 6.3 and 4.11:** Is the calibration failure due only to changing failure rates? Does enhancement inflate the confidence of *wrong* detections?

## 2. Data used (and its limits)

| Source | Contents | Used for |
|---|---|---|
| `results/core/trust/trust_scores.csv` | 13,824 frames: stratum, failure label, missed-pedestrian label, trust *T*, *R_est*, *R_true*, mean confidence | Analyses A–C |
| `results/core/metrics_yolo26m_{off,on}.csv` | Per-stratum detection metrics, enhancement off and on | Analysis D |
| `src_core/paper_stats.py` | Reused `group_of` (cluster IDs) and `ece` | Same definitions as the paper |

**Not possible from these files:** the per-frame meta-features, F1 scores and annotation counts were not saved. That rules out learned confidence-only baselines, failure-label sensitivity, empty-frame relabelling and runtime-configuration accuracy; all of these need the datasets.

## 3. Method

**Splits.** Frames from `bdd_train_clear` (the trust model's training data) are excluded throughout.
- *Test pool:* 20 strata (all held-out strata except `bdd_val_clear`).
- *Real test pool:* 11 strata (the 20 minus the 9 synthetic ones).
- `bdd_val_clear` is used **only** to fit the one learned policy (logistic regression), so nothing is tuned on the test strata.

**Targets** (what an alert should catch):
- `under`: danger underestimated, *R_true − R_est* > 0.1 (the paper's blind-spot target);
- `fail`: detector failure (the paper's label);
- `fail_person`: at least one annotated pedestrian missed.

**Alert policies** (higher score = alert first):

| Policy | Score |
|---|---|
| Trust only | 1 − *T* |
| Confidence only | 1 − mean confidence |
| Danger only | 1 − *R_est* (low apparent danger is suspicious) |
| Fused risk | 0.5 *R_est* + 0.5 (1 − *T*), a conventional single risk number |
| Two-axis | (1 − *T*)(1 − *R_est*): high when trust **and** apparent danger are both low |
| Learned fusion | logistic regression on *T*, *R_est*, *T*·*R_est*, fitted on `bdd_val_clear` to predict `under` |

**Metrics.**
- AUROC, plus recall and precision when alerting on a fixed share (5%, 10%, 20%) of frames, so all policies use the same alert budget.
- Differences between policies: paired cluster bootstrap (1,000 resamples of whole videos/recordings, same clusters as the paper; paired views share a cluster).
- Paper quadrant (T < 0.5 and R_est < 0.4, 839 frames over all 21 held-out strata) against the 839 frames with the lowest *R_est*.

**Within-condition checks.**
- Per-stratum AUROC averaged over strata (macro).
- *Condition-only* score: each frame gets its stratum's mean trust, so it can only rank conditions, not frames.
- *Within-stratum centred* trust: *T* minus its stratum mean, which removes all between-condition information.
- *Balanced pool:* 200 random frames per stratum.

**Calibration.** ECE (10 bins) and Brier score of *p* = 1 − *T* per domain and per stratum, next to the observed failure rate and the mean predicted probability.

## 4. Findings

### A. Decoupled vs fused alert policies (20 test strata)

| Policy | `under` AUROC | `under` recall @10% | `fail_person` AUROC | `fail_person` recall @10% | `fail` AUROC |
|---|---|---|---|---|---|
| Danger only | **0.862** | **34.5%** | 0.336 | 5.2% | 0.461 |
| Learned fusion | 0.860 | 34.5% | 0.394 | 5.1% | 0.516 |
| Two-axis | 0.776 | 33.6% | 0.521 | 6.3% | 0.635 |
| Confidence only | 0.627 | 26.6% | 0.475 | 5.1% | 0.600 |
| Trust only | 0.542 | 3.9% | 0.702 | 19.1% | **0.731** |
| Fused risk | 0.326 | 0.3% | **0.750** | **20.1%** | 0.702 |

Paired differences (95% cluster-bootstrap CI):

| Comparison | Target | Recall @10% | AUROC |
|---|---|---|---|
| Two-axis − Danger only | `under` | −0.009 [−0.026, +0.010] | **−0.087 [−0.105, −0.070]** |
| Two-axis − Fused risk | `under` | +0.333 [+0.307, +0.368] | +0.450 [+0.422, +0.478] |
| Learned fusion − Danger only | `under` | 0.000 [−0.003, +0.001] | −0.003 [−0.006, −0.000] |
| Two-axis − Danger only | `fail_person` | +0.011 [+0.006, +0.019] | +0.185 [+0.161, +0.206] |
| Two-axis − Fused risk | `fail_person` | −0.138 [−0.160, −0.119] | −0.228 [−0.265, −0.187] |

The 11 real test strata give the same picture (see `outputs/policy_comparison.csv` and `outputs/policy_diffs.csv`).

Paper quadrant vs danger only at the same number of flags (all 21 held-out strata):

| Flag rule | Frames | `under` precision | `under` recall | Failure rate | Missed ped. |
|---|---|---|---|---|---|
| Paper quadrant (T < 0.5, R_est < 0.4) | 839 | 65.7% | 29.1% | 66.9% | 22.9% |
| 839 lowest *R_est* (danger only) | 839 | 63.6% | 28.2% | 61.5% | 19.5% |

### B. Pooled vs within-condition AUROC (all 21 held-out strata)

| Measure | Trust | Confidence |
|---|---|---|
| Pooled AUROC (paper) | 0.739 | 0.610 |
| Macro average over 21 strata | 0.723 | 0.646 |
| Macro average over 12 real strata | 0.709 | 0.628 |
| Balanced pool, 200 frames/stratum | 0.721 | 0.618 |
| Condition-only score (stratum-mean trust) | 0.636 | — |
| Within-stratum centred trust | 0.708 | — |

Per domain (pooled within the domain): ACDC 0.678 vs 0.603; BDD weather 0.737 vs 0.663; Cityscapes 0.728 vs 0.660; Synthetic 0.754 vs 0.683; BDD clear 0.761 vs 0.654.

### C. Calibration per domain (raw *p* = 1 − *T*)

| Group | Failure rate | Mean predicted *p* | ECE | Brier |
|---|---|---|---|---|
| BDD weather | 0.498 | 0.468 | 0.062 | 0.212 |
| ACDC | 0.525 | 0.554 | 0.101 | 0.236 |
| Cityscapes | 0.715 | 0.606 | 0.132 | 0.209 |
| Synthetic | 0.538 | 0.425 | 0.118 | 0.218 |
| Extremes: Cityscapes dense fog | 0.741 | 0.540 | 0.208 | 0.228 |
| Synthetic blur 5 | 0.815 | 0.500 | 0.336 | 0.268 |
| ACDC fog | 0.316 | 0.465 | 0.175 | 0.245 |

Full per-stratum table: `outputs/calibration_per_domain.csv`.

### D. Enhancement and confidence (enhancement on minus off, identical frames)

- Mean true-positive confidence changes by at most **0.012** (ACDC night).
- Mean false-positive confidence changes by at most **0.007** (ACDC night).
- Precision falls by **3.4 points** at BDD100K night and **2.1 points** in Cityscapes dense fog, so enhancement adds false positives there without making them more confident on average.

Full table: `outputs/enhancement_confidence.csv`.

## 5. Inferences and how we got there

1. **For flagging underestimated danger, the danger axis does the work and trust adds almost nothing.**
   - Danger only reaches AUROC 0.862 for `under`. The two-axis score is significantly *worse* (−0.087, CI excludes 0) and no better in recall at a 10% budget (CI includes 0).
   - A logistic regression free to combine *T* and *R_est* in any way converges on danger only (difference ≈ 0).
   - At the paper's own quadrant size, adding the trust condition raises underestimation precision by only about 2 points (65.7% vs 63.6%).
   - **Implication for the paper:** the sentence "neither axis alone identifies the blind spot" in Sect. 4.10 is contradicted. The danger axis alone does. The paper already states that most of the signal comes from the danger axis; only that sentence goes further than the data.

2. **A conventional fused risk score really is blind to underestimated danger.** It ranks underestimated frames *last* (AUROC 0.326, recall 0.3% at a 10% budget), because those frames have low apparent danger. This backs the paper's motivating argument against a single fused number built from detections.

3. **The two questions need two outputs, but not a combined quadrant rule.**
   - *Missed pedestrians* are caught best by fused risk (0.750) and trust (0.702), and poorly by danger only (0.336) or the two-axis score (0.521). They mostly occur in busy, high-danger frames, not in the low-low quadrant.
   - *Underestimated danger* is caught best by danger only.
   - No single score is good at both, which is a data-backed argument for reporting trust and danger separately and reading each against its own question. The quadrant as a single "blind-spot detector" is not supported.

4. **The trust gain is real within conditions but smaller than the pooled figure suggests.**
   - A score that knows only the stratum already reaches 0.636, so pooling across conditions with different failure rates rewards ranking whole conditions.
   - With that removed (within-stratum centring), trust still reaches 0.708, and the macro (0.723 vs 0.646) and balanced-pool (0.721 vs 0.618) comparisons keep a clear margin over confidence.
   - The within-condition gain is about +0.08, against +0.129 pooled. ACDC stays the weakest domain.

5. **Miscalibration goes in both directions, so prevalence change is not the whole story.**
   - On hard strata the model *under*-predicts failure (dense fog 0.54 vs 0.74; blur 5 0.50 vs 0.82); on ACDC fog it *over*-predicts (0.47 vs 0.32).
   - BDD weather, which shares the training camera, is reasonably calibrated (ECE 0.062).
   - This supports the softened wording now in the manuscript ("may contribute").

6. **Enhancement does not raise the mean confidence of wrong detections, but it does add some.** The manuscript now says this; it does not show that the enhanced detector is calibrated.

## 6. Open directions suggested by these results

- Train or tune a monitor directly on the danger-gap target, since trust trained on detection failure does not predict it (AUROC 0.54).
- Report macro-averaged and within-stratum AUROC next to the pooled figure.
- Reframe the readout as two separately interpreted outputs, using a missed-person alert from trust or fused risk and an underestimation alert from low apparent danger, and evaluate both at matched alert budgets.
- Per-condition calibration, for example selected by the weather classifier.
- Still needs the datasets: learned confidence/count baselines, failure-label sensitivity (including empty frames), runtime-configuration accuracy and disjoint manifests.

## 7. Reproduce

From the repository root:

```bash
python research_notes/2026-11-07_offline_analyses/offline_analyses.py
python research_notes/2026-11-07_offline_analyses/enhancement_confidence.py
```

Outputs are written to `outputs/`; `outputs/console_output.txt` is the full printed log, including the macro and condition-only numbers in Section 4B. Bootstrap seed 0, 1,000 resamples; the balanced pool uses `random_state=0`.

## 8. Files

| File | Contents |
|---|---|
| `offline_analyses.py` | Analyses A–C |
| `enhancement_confidence.py` | Analysis D |
| `outputs/policy_comparison.csv` | AUROC and recall/precision at 5/10/20% for every policy, target and pool |
| `outputs/policy_diffs.csv` | Paired bootstrap differences between key policies |
| `outputs/quadrant_vs_danger_only.csv` | Paper quadrant vs danger only at the same flag count |
| `outputs/auroc_per_stratum.csv`, `outputs/auroc_per_domain.csv` | Within-condition AUROC |
| `outputs/calibration_per_domain.csv` | ECE, Brier, failure rate and mean predicted probability per domain and stratum |
| `outputs/enhancement_confidence.csv` | TP/FP confidence and precision change with enhancement |
| `outputs/console_output.txt` | Full printed output of `offline_analyses.py` |
