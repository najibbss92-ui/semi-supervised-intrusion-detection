# Phase 4 - Final comparison report

This report is generated from `results/results_unsw.csv` and the optional graph-coverage file. No model was trained and no test label was read in this phase.

## 1. Best model

**UNSW-NB15.** The Setting S winner by the main rule is **Self-Training**, with mean Recall 0.9898, F1 0.8573, FPR 0.3922 and Accuracy 0.8181 over 10-50% labeled data. It wins 2 of the 4 labeled percentages. The Recall-only rule picks Self-Training, the F1-only rule picks Self-Training, and the F1-then-FPR rule picks Self-Training; the four rules all agree.

## 2. Did unlabeled data help?

**UNSW-NB15, Setting S at 10%.** Paired flags versus Baseline A: Self-Training (F1 loss, Recall gain); Label Propagation (F1 not clearly significant, Recall loss); Label Spreading (F1 not clearly significant, Recall loss).
Clear F1 gains are flagged for none; clear Recall gains are flagged for Self-Training. The evidence is mixed, and the metrics where no gain is flagged should be read as Baseline A being better than or equal to the semi-supervised choice.
**UNSW-NB15, Setting F at 10%.** Self-Training versus Baseline A: Self-Training (F1 loss, Recall gain).
In Setting F the flags are metric-dependent; do not claim that Self-Training is better overall unless both F1 and Recall are flagged as gains.

## 3. Effect of the labeled percentage

**UNSW-NB15.**
Setting S:
- Self-Training: Recall changes by -0.0095 from 10% to 50% (monotonic non-decreasing: False); F1 changes by +0.0318 (monotonic: True).
- Label Propagation: Recall changes by +0.0428 from 10% to 50% (monotonic non-decreasing: True); F1 changes by +0.0057 (monotonic: True).
- Label Spreading: Recall changes by +0.0518 from 10% to 50% (monotonic non-decreasing: True); F1 changes by +0.0063 (monotonic: False).
- Baseline A (RF labeled only): Recall changes by +0.0001 from 10% to 50% (monotonic non-decreasing: False); F1 changes by +0.0187 (monotonic: True).
Setting F:
- Self-Training: Recall changes by -0.0068 from 10% to 50% (monotonic non-decreasing: False); F1 changes by +0.0172 (monotonic: True).
- Baseline A (RF labeled only): Recall changes by -0.0013 from 10% to 50% (monotonic non-decreasing: False); F1 changes by +0.0028 (monotonic: True).
Where a curve is not monotonic, the small movements are within seed noise; do not read them as a real decline. More labels gave little improvement: the F1 change from 10% to 50% ranges from +0.0057 to +0.0318 in Setting S; +0.0028 to +0.0172 in Setting F.

## 4. Recall / FPR trade-off and the trivial reference
**UNSW-NB15.** The trivial all-Attack reference has Recall 1.0000, F1 0.7102 and FPR 1.0000. At 10%, Self-Training has Recall 0.9956 and FPR 0.4645, while Baseline A has Recall 0.9830 and FPR 0.3977. On UNSW-NB15 the false-alarm rate stays high (about 0.35 at 10%): the models beat the trivial classifier in F1 (about 0.87 vs 0.71) but flag roughly one in three Normal records as Attack.

## 5. Graph coverage (supplementary)

UNSW-NB15:
  Label Propagation: NaN share at 10% is 2.1110% of test rows (1738.0 ± 342.0 rows); it does not reach 0% within 10-50% (residual 0.0004% of test rows at 50%).
    At 10%, Baseline A recall is 0.9830; Label Propagation as-is recall is 0.9295, so the as-is gap is 5.35 points. On covered rows only, recall is 0.9425 and the remaining gap is 4.06 points; covered-row recall explains 1.30 points, i.e. 24.2% of the as-is gap.
  Label Spreading: NaN share at 10% is 2.1110% of test rows (1738.0 ± 342.0 rows); it does not reach 0% within 10-50% (residual 0.0004% of test rows at 50%).
    At 10%, Baseline A recall is 0.9830; Label Spreading as-is recall is 0.9197, so the as-is gap is 6.33 points. On covered rows only, recall is 0.9325 and the remaining gap is 5.05 points; covered-row recall explains 1.28 points, i.e. 20.2% of the as-is gap.

SUPPLEMENTARY: the main results and every ranking use the as-is numbers. Covered and fallback numbers are shown here for diagnosis only and are never substituted into the master table.

## 6. Limitations
- Graph methods were run on a 3,000-record stratified subset, not on the full training set.
- Setting S uses the 3,000-record subset and Setting F uses the full training set, so their training times are not comparable as algorithm speed.
- Graph methods have NaN-probability rows at low labeled percentages, so their ROC-AUC is approximate (see Section 5).
- Only three seeds were used, so differences smaller than the seed standard deviation are not conclusive.
- The official UNSW-NB15 train/test split has different Attack proportions.
- Only one dataset (UNSW-NB15) was studied, so conclusions may not generalize to other benchmarks.
- One-hot features can distort kNN distances.
- Hyperparameters were left at their defaults and were not tuned.
- The test-set results informed the choice of model, so the reported numbers are slightly optimistic.

No claim of statistical significance is made: with three seeds, a paired difference that is not larger than its standard deviation is reported as 'not clearly significant'.