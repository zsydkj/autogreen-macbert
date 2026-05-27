# Data directory

This folder contains public templates only.

Recommended local layout:

```text
data/
├── raw/                         # raw reports or parsed disclosure files, not tracked
├── private/                     # proprietary datasets, not tracked
├── unlabeled_corpus.txt          # one line per sentence/paragraph for DAPT
├── train.csv
├── valid.csv
├── test.csv
├── predict_input.csv
└── panel_validation.csv
```

Do not commit proprietary disclosure texts, paid ESG scores, or firm-level panel data unless permission is granted.
