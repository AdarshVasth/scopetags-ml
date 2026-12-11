# Validation — 11 December 2026

Executed locally on Python 3.12.16 (Linux). Exact dependency versions are in requirements-tested.txt. Main packages: scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, Streamlit 1.68.0, pytest 9.2.0.

- `python -m pytest -q`: **13 passed** in 2.73 seconds, including executable Streamlit interactions.
- `python evaluate.py`: trained actual TF-IDF/logistic models, selected thresholds on validation data, and exported the complete 240-example dataset and all 32 held-out predictions.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q dataset.py model.py app.py evaluate.py tests`: succeeded.
- Launched Streamlit on loopback port 8541; `/_stcore/health` returned HTTP 200 and `ok`, then terminated the server.

Tests verify split sizes, disjoint style groups, exact duplicate absence, all 16 label combinations per split, binary labels, deterministic generation, threshold choices against hand-computed confusion counts, invalid probabilities, train-only vocabulary/classifier fit calls, validation-only threshold reconstruction, no extra fitting during evaluation, test-only vocabulary absence, multilabel prediction behavior, unknown vocabulary, convergence, metric recomputation from the exported decisions, baseline behavior, repeatability, ID independence, overlap/malformed-data rejection, and UI changes for edited/unknown/blank briefs.

The current LogisticRegression alpha API is used; the deprecated C argument is not passed. The final evaluation and test run completed without deprecation warnings.

Measured micro-F1 0.9421487603305785, macro-F1 0.93, exact-set accuracy 0.78125 (25/32), Hamming loss 0.0546875 (7/128). These measure a small template-generated test set with only two writing styles. They do not establish performance on real freelance briefs or semantic understanding.

The health endpoint checks startup; AppTest separately exercises interface behavior. No manual cross-browser audit, hosted deployment, real-client validation, calibration study or platform outside this Linux/Python environment was verified.
