# Explaining our preparation code

This is a guide for understanding the implementation and preparing the report
and Q&A. It describes what the code does, why we chose it, and what it cannot
establish. It is not a slide deck or a claim that model experiments are complete.

## The whole experiment in one paragraph

TabDPT predicts a query's class using labeled reference examples called context.
We deliberately hide some query measurements and compare how to handle them:
leave the context unchanged, hide random context columns, hide the matching
columns, hide a selected subset, or fill the query's gaps from training examples.
We keep the model frozen and, for the paired comparison, keep the reference row
IDs fixed so changes in the chosen examples do not obscure the treatment effect.

## 1. Separate examples before learning statistics

`data.py` creates training, validation and test sets. Training supplies reference
examples and fitted statistics. Validation chooses settings. Test measures final
performance. Stratification preserves approximately the class proportions in
each part; labels are used for split allocation, not as imputer inputs.

Our 60/20/20 split and seed 42 are explicit extension defaults. They are not the
paper's few-shot split. Stable source row IDs let us check that examples have
not crossed boundaries or changed order. They are never model features.

## 2. Recognize missing data already present

In Pima Diabetes, zeros in glucose, blood pressure, skin thickness, insulin and
BMI are treated as unavailable measurements in our extension. A patient can
have zero pregnancies, so that zero remains. Existing missing values also remain.
This fixed rule does not estimate a statistic from the held-out data.

For faithful paper reproduction, preserve the original numeric values first and
then follow the verified paper protocol. Improving cleaning in the extension
does not authorize silently changing the reproduction experiment.

## 3. Add controlled missingness

`missingness.py` records three boolean masks: naturally missing, newly hidden,
and their union. Keeping them separate prevents us from claiming that a value
already missing was newly removed. The model sees the union.

- Random-cell hiding starts with an independent probability for each observed
  cell. If it hides every observed value in a query, we retain one randomly.
  This safeguard makes it constrained MCAR, not strict independent MCAR.
- Shared-column hiding simulates a measurement becoming unavailable across a
  group of queries. It selects a rounded number of columns and skips a choice
  that would erase any query completely. This can affect which columns are chosen.

For eight features, a requested 30% column outage rounds to two columns, or 25%.
Natural missingness can also change the fraction of observed cells newly hidden.
That is why requested and realized rates are both recorded. Naturally all-missing
input queries are rejected rather than silently invented or dropped.

## 4. Supply understandable alternatives to native filling

`imputation.py` fits only on training features. It never takes test labels.

**I1, median/mode:** for a missing numerical field, use the training median; for
a categorical field, use the most frequent training category. For example, a
training column [10, 20, 90] has median 20. Category-count ties use alphabetical
order, making the result repeatable.

**I2, kNN:** compare the incomplete query to training examples using only fields
observed in both. Numerical differences are divided by the training standard
deviation so units do not dominate distance. Categorical matches contribute 0
and mismatches 1. Average squared contributions over shared fields and take the
square root. For each missing field, use up to five closest eligible donors
that actually have that field: numerical mean or categorical mode.

All missing fields use distances based on the original incomplete query; newly
filled values do not influence subsequent distances. Query rows never donate to
each other. If no usable donors exist, fall back to training median/mode. A
constant numerical training column uses scale 1; a completely missing training
column raises an error because no training estimate exists.

This is a documented mixed-type kNN implementation, not sklearn's KNNImputer or
missForest. Standardized distance is a reasonable baseline, not a guarantee of
semantic similarity. Donors with different amounts of shared information can
have comparable distances. Filling every gap does not establish that the values
are accurate or that TabDPT predictions improve.

## 5. Compare like with like

If M1 and M3 use different patients as context, a score change could come from
different reference examples rather than masking. Therefore the primary paired
comparison freezes query IDs, missingness masks, context IDs, model/checkpoint,
and compatible fitted preprocessing/settings. I1/I2 also reuse those contexts.

M2 asks whether any apparent improvement is just from removing information.
M4 asks whether keeping some context information is better than exact alignment.
Its feature ranking (`feature_ranking.py`) and the validation-only fraction choice
(`scripts/select_m4_fraction.py`) are implemented; each dataset's fraction is fixed
on validation before any test run.
M0 means no *synthetic* missingness and can still contain natural gaps; it is a
reference, not a guaranteed upper bound.

The professor's concern about M3 matters: if native processing turns masked
columns into constants, M3 may function as feature suppression. Inspect the
actual model code and report that honestly rather than implying a new network.

## 6. Score predictions and preserve their identity

`evaluation.py` receives true labels only after prediction. It requires explicit
probability-column class names to avoid scoring the wrong class as positive.

| Metric | Plain-language meaning | Better direction |
| --- | --- | --- |
| ROC-AUC (primary) | How well positive examples rank above negative ones | Higher |
| Accuracy | Fraction of correct class predictions | Higher |
| Balanced accuracy | Average recall across the two classes | Higher |
| Log loss | Penalty for wrong probabilities, especially confident mistakes | Lower |

We use argmax for class predictions, without test-set threshold tuning. When a
subset has only one class, the helper explicitly leaves AUC and binary balanced
accuracy undefined. Failures and missing metrics stay visible rather than
becoming zeros or disappearing from summaries.

Paired deltas mean method minus M1 on the same condition. Mean and sample
standard deviation across mask seeds describe sensitivity to missingness on a
fixed split. Three mask seeds are not three independent datasets, and these
summaries do not establish statistical significance or universal superiority.

## 7. What tests and the 54-condition run prove

Tests check specific examples and safeguards: intended zeros, disjoint splits,
repeatable masks, training-only imputer fits, categorical behavior, class order,
paired identities and saved-data round trips. The grid run confirms successful
real-data preparation. Hashes help detect changed files or identities; they do
not prove a scientific protocol is valid by themselves.

None of this proves TabDPT benefits from alignment. That requires real predictions
and honest analysis, including negative results and failures. The model adapter
must still avoid leakage; an API cannot prevent every misuse of its arguments.

## Preparing for the professor's questions

Each author should be able to answer: What goes into my function? What comes out?
Which data can it access? What decision does it implement? What test checks it?
What limitation could affect the conclusion? If any answer is unclear, inspect
that function and a small example before adding more experiments.

For the 10–15 minute presentation, retain a simple story: question, missing-query
example, fair comparison, measured results, interpretation and limitations.
Save real result tables and provenance as experiments finish; do not substitute
test counts or mock plots for scientific findings. Explain AI assistance and
each person's actual contributions in the report.
