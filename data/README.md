# Original fictional brief dataset

All text is original and template-generated under this repository's MIT license. No client listing, contact information, personal record or external dataset was copied. Labels describe requested work, not applicants or eligibility.

- briefs.csv: all 240 examples, explicit split, style group, English text and four binary labels.
- test_audit.csv: all 32 test texts with true labels, predicted labels and independent scores. Floating scores are rounded to 10 decimal places.
- per_label.csv: precision, recall, F1, support and frozen validation threshold for each tag.
- metrics.json: full-precision aggregate results, split counts, thresholds and learned vocabulary size.

Run `python evaluate.py` to regenerate these files. The generator is deterministic with no randomness. Ten writing styles form training, three form validation, two form test; full phrase variants and contexts are held out by split. Individual words, boilerplate and all 16 tag combinations recur. Examples sharing a style are related; this is not an independent real-client sample.

The empty tag set is represented by proofreading/contact-copy tasks. The model has no fifth “other” classifier. See README.md for the label rubric, threshold selection, metrics and limitations.
