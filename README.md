# ScopeTags ML

A local **multilabel NLP demo** for small freelance web briefs. Paste an English brief and inspect suggested tags for React work, responsive layout, REST API integration and dashboards. A brief may receive several tags or none; this is different from choosing one mutually exclusive category.

Uses real trained TF-IDF features and four logistic classifiers, with decision thresholds selected on validation data. No LLM, remote inference, paid service, account, API key, scraped listing or pretrained weight is needed. Internet is required for dependency installation; the app then runs locally.

## Run

Tested on Python 3.12.16, Linux. Python 3.12 is recommended; other platforms have not been verified.

```bash
git clone https://github.com/AdarshVasth/scopetags-ml.git
cd scopetags-ml
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py
```

Open the localhost address Streamlit prints. Edit **Brief to tag**, review scores and thresholds, and download the tag table or test audit. The app retrains its small experiment in memory and caches it; no pickle or external model is loaded. It sends no messages or applications. Loopback binding and disabled telemetry are in `.streamlit/config.toml`.

```bash
python evaluate.py      # regenerate dataset and evaluation artifacts
python -m pytest -q    # mathematical, model, leakage and interface checks
python -m pip check
```

`requirements-tested.txt` records exact tested packages, including transitive dependencies. `requirements.txt` gives top-level version ranges for a fresh resolver. scikit-learn **1.10 or newer** is required because the code uses the current `LogisticRegression(alpha=0.125)` API rather than deprecated `C`.

## Tag meanings

| Tag | Positive scope in this teaching dataset |
|---|---|
| react | React components, props, state, effects or JSX work |
| responsive | CSS layout adaptation, breakpoints, phone/tablet widths or overflow |
| rest_api | HTTP/REST requests, fetch, JSON responses, loading or error integration |
| dashboard | Overview/reporting screens with cards, tables, metrics, charts or filters |

These definitions label requested deliverables, not developer eligibility, effort, price, employer legitimacy or whether a job is worth applying for. Non-web wording can legitimately have an empty label set. Negated or ambiguous requests can still confuse this model.

## Architecture

- `dataset.py`: original phrase bank, writing styles, all 16 label combinations and deterministic split construction.
- `model.py`: input checks, train-only vocabulary/IDF fitting, independent classifiers, validation threshold selection and metrics.
- `app.py`: editable brief, selected tags, independent score table/chart and CSV downloads.
- `evaluate.py`: regenerate data and actual measured results.
- `tests/`: split audits, leakage guards, threshold mathematics, prediction checks, metrics and executable Streamlit interactions.
- `data/`: complete redistributable examples, test predictions, per-label metrics and protocol JSON.
- `docs/`: student learning guide and validation record.

### Training and prediction

1. Fit `TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True)` on **training texts only**. This learns a 442-entry vocabulary and IDF weights for words and adjacent word pairs.
2. Fit `OneVsRestClassifier(LogisticRegression(alpha=0.125, max_iter=1000, solver='lbfgs'))` on the four-column binary label matrix. Multilabel binary relevance trains one independent classifier per label; co-occurrence is not explicitly modelled.
3. Transform validation texts without refitting. For each label choose the threshold with best validation F1 from 0.20 to 0.80 in increments of 0.05. Ties prefer the threshold nearest 0.50, then the larger one.
4. Freeze the vectorizer, classifiers and thresholds. Transform new text and independently select each label when its score is greater than or equal to its threshold.

Selected thresholds in this run: React 0.30, responsive 0.50, REST API 0.40, dashboard 0.50. Scores need not sum to one. They are not calibrated confidence or a guarantee of correct scope. With zero recognized training vocabulary, the interface shows an unsupported-input notice and withholds tags; partial vocabulary overlap does not establish that an input is supported. Blank inputs are also handled without running prediction.

## Data and evaluation protocol

All 240 examples are **original, template-generated fictional briefs**, not client postings. No personal or proprietary data is used. The generator combines four phrase variants per tag for training, two new variants for validation and two new variants for test. Each writing style supplies its own opening and fictional site context. All 16 combinations of four binary tags, including the empty set, occur once per writing style.

| Split | Examples | Style groups | Purpose |
|---|---:|---:|---|
| Training | 160 | 10 | Fit vocabulary, IDF and classifier weights |
| Validation | 48 | 3 | Select per-label decision thresholds |
| Test | 32 | 2 | Report performance after all decisions are frozen |

Writing styles and full tag phrases are disjoint across splits, and exact text duplicates are checked. **Individual words, technology names, the shared boilerplate and all label combinations recur across splits.** This is a modest phrase-variant check, not a robust unseen-domain or unseen-combination benchmark. Test examples within each of the two style groups are strongly related; 32 rows should not be interpreted as 32 independently sampled real clients. No test labels are used for fitting or threshold selection.

The baseline predicts a label whenever its training prevalence is at least 0.5. Every label occurs in exactly half the training examples, so this baseline predicts all four tags for every brief.

### Actual fixed-run results

| Method | Micro-F1 ↑ | Macro-F1 ↑ | Exact tag-set accuracy ↑ | Hamming loss ↓ |
|---|---:|---:|---:|---:|
| TF-IDF multilabel | 0.942149 | 0.930000 | 0.781250 | 0.054688 |
| Training prevalence | 0.666667 | 0.666667 | 0.062500 | 0.500000 |

- Micro-F1 pools TP/FP/FN across all 128 test label decisions.
- Macro-F1 averages the four label F1 scores equally.
- Exact tag-set accuracy requires all four decisions to match: **25 of 32 briefs**.
- Hamming loss is the fraction of wrong individual decisions: **7 of 128**.

Full-precision aggregates are in `data/metrics.json`, per-label support and scores in `data/per_label.csv`, and every test prediction in `data/test_audit.csv`. There is no real-client validation, probability calibration or broad accuracy claim.

## Limitations and rights

The dataset has deliberately obvious lexical signals and balanced label combinations. Natural briefs may contain negation, implied tasks, misspellings, unfamiliar frameworks, mixed languages or requirements outside these four tags. Thresholds are selected on only three related writing styles; F1 may change substantially on real data. No cross-validation, confidence intervals, semantic reasoning, dependency extraction, cost estimation or workload recommendation is implemented. Review all tags yourself.

Original source and generated samples are MIT licensed. Third-party packages retain their own licenses. No external images or recordings, credentials or personal files are bundled. No hosted deployment or manual cross-browser audit was performed.

Read [the learning guide](docs/LEARNING_GUIDE.md) for a one-hour study path and [validation](docs/VALIDATION.md) for the checks actually run.

## Official API references

Checked on **11 December 2026** against current official documentation:

- [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): vocabulary learning, TF-IDF and n-gram settings.
- [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html): binary indicator matrices for independent multilabel classifiers.
- [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html): current alpha regularization API and sparse input.
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest): from_file and explicit reruns after widget changes.
