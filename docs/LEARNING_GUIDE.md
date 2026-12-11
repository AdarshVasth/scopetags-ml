# Learn ScopeTags in one hour

## 1. See why multilabel matters (10 minutes)

“Fix React state and fetch REST API data” requests two types of work. A single-category classifier would discard information. ScopeTags uses a vector such as `[1,0,1,0]` in the fixed order React, responsive, REST API, dashboard. `[0,0,0,0]` is permitted.

Open dataset.py, find LABELS and inspect the phrase bank. Labels come from the generator's requested clauses, not a dictionary lookup during prediction. The actual classifier learns weights from the training text vectors.

## 2. Trace TF-IDF and binary relevance (15 minutes)

TF-IDF represents text as sparse word/word-pair weights. Vocabulary and IDF are learned from training documents. Unseen words do not magically acquire meaning. Four logistic classifiers each answer one yes/no question. Their scores are marginal estimates; unlike mutually exclusive class probabilities, their sum need not equal one.

Read fit in model.py. Notice where fit_transform occurs and where transform is used instead. Validation and test text must not change the vocabulary or IDF. Then inspect one classifier's coef_ and vectorizer.get_feature_names_out() to explore influential words. Weights indicate associations, not causal explanations.

## 3. Work out threshold selection (10 minutes)

For one label, scores `[0.7,0.6,0.4,0.1]` and truth `[1,1,0,0]` are perfectly separated at 0.5. Raising a threshold usually trades recall for precision. ScopeTags tries a fixed grid on validation data; it never selects a threshold using the final test answers. The tie policy makes the choice reproducible.

Try test_threshold_f1_and_tie_policy. It checks the result with explicit confusion counts: `F1 = 2TP / (2TP + FP + FN)`.

## 4. Audit metrics (10 minutes)

Read data/test_audit.csv. Count incorrect label cells to obtain Hamming loss. Count rows with no incorrect cells to obtain exact tag-set accuracy. Micro-F1 pools confusion counts; macro-F1 gives each label equal weight. A baseline that says every tag can obtain nonzero F1 while having poor exact-set accuracy.

## 5. Challenge the demo (15 minutes)

Compare a clear positive brief with “No React work is needed; only proofread the text.” The model may misread negation because lexical patterns dominate. This is a limitation to discuss, not a reason to claim semantic understanding. Unknown-vocabulary input gets a notice, but familiar filler words can still pass that simple check.

## Internship questions

1. How does multilabel classification differ from multiclass classification?
2. Why can four scores sum to more than one?
3. How does vocabulary fitting on test text cause leakage?
4. Why tune thresholds on validation data and keep test data separate?
5. When would micro-F1 hide a weak rare-label classifier?
6. Why are template test scores insufficient evidence for real client briefs?
7. How would you evaluate negation and unseen terminology without repeatedly tuning on test examples?

## A useful next step

Create a separately licensed, manually annotated set of realistic briefs, including negatives and ambiguous cases. Define the annotation rubric before scoring. Keep entire source/style groups together, reserve a final test set, and use validation only for tuning. Evaluate per-label precision and recall under realistic prevalence. Do not silently replace the committed benchmark with favorable examples.
