# AutoGreen-MacBERT

AutoGreen-MacBERT is a reproducible research codebase for identifying green strategic orientation in Chinese automotive supply-chain disclosures. The project implements the full workflow described in the paper:

1. report text cleaning and candidate sentence generation;
2. green-theme dictionary screening;
3. domain-adaptive pre-training with masked language modeling;
4. multi-task AutoGreen-MacBERT fine-tuning;
5. sentence-level prediction for the main label, mixed flag, and nine action elements;
6. firm-year TGSO index construction;
7. panel regression validation with firm and year fixed effects.

The code uses English identifiers, comments, logs, and documentation. Chinese text appears only in example data and the green keyword resource because the task is designed for Chinese disclosure texts.

## Project layout

```text
.
├── configs/
│   └── default.yaml
├── data/
│   ├── examples/
│   │   ├── labeled_sentences.csv
│   │   ├── panel_data.csv
│   │   └── raw_reports.csv
│   └── keywords/
│       └── green_terms.txt
├── scripts/
│   ├── build_tgso.py
│   ├── prepare_candidates.py
│   ├── predict_sentences.py
│   ├── run_demo.py
│   ├── run_panel_regression.py
│   ├── split_labeled_data.py
│   ├── train_baseline.py
│   ├── train_dapt.py
│   └── train_multitask.py
├── src/
│   └── autogreen/
│       ├── data/
│       ├── index/
│       ├── models/
│       ├── preprocessing/
│       ├── regression/
│       ├── training/
│       └── utils/
└── tests/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA environment before running the training scripts.

## Data schema

### Raw report file

`data/examples/raw_reports.csv` illustrates the expected input for disclosure text preprocessing.

| column | meaning |
|---|---|
| `firm_id` | listed firm identifier |
| `year` | disclosure year |
| `source` | report type or file source |
| `text` | raw disclosure text |

### Labeled sentence file

`data/examples/labeled_sentences.csv` illustrates the expected supervised learning file.

Required columns:

- `firm_id`
- `year`
- `sentence_id`
- `text`
- `main_label`: one of `non_green`, `symbolic_green`, `substantive_green`
- `mixed_flag`: `0` or `1`
- nine binary action columns:
  - `energy_saving`
  - `emission_reduction`
  - `clean_production`
  - `green_r_and_d`
  - `green_supply_chain`
  - `battery_recycling`
  - `green_products_services`
  - `environmental_compliance`
  - `environmental_management_investment`

## Minimum runnable demo

The following command runs a lightweight end-to-end demonstration using rule-based mock predictions. It verifies that preprocessing, candidate screening, TGSO construction, and panel regression are connected correctly without downloading a pretrained model.

```bash
python scripts/run_demo.py --config configs/default.yaml --output-dir outputs/demo
```

The demo creates:

```text
outputs/demo/candidates.csv
outputs/demo/predictions.csv
outputs/demo/tgso.csv
outputs/demo/regression_results.txt
```

## Full research workflow

### 1. Generate candidate sentences

```bash
python scripts/prepare_candidates.py \
  --input data/examples/raw_reports.csv \
  --keywords data/keywords/green_terms.txt \
  --output outputs/candidates.csv \
  --min-keyword-hits 2
```

The candidate screening rule keeps a sentence or sentence fragment only when it matches at least two green-related terms. This implements the paper's front-end green-theme screening step.

### 2. Split labeled data

```bash
python scripts/split_labeled_data.py \
  --input data/examples/labeled_sentences.csv \
  --output-dir outputs/splits \
  --seed 42
```

The default split is stratified by `main_label` and uses an 8:1:1 train-validation-test ratio.

### 3. Domain-adaptive pre-training

```bash
python scripts/train_dapt.py \
  --config configs/default.yaml \
  --train-text outputs/candidates.csv \
  --output-dir outputs/dapt_macbert
```

This step uses masked language modeling to adapt the MacBERT encoder to automotive supply-chain disclosure text.

### 4. Multi-task fine-tuning

```bash
python scripts/train_multitask.py \
  --config configs/default.yaml \
  --train-file outputs/splits/train.csv \
  --valid-file outputs/splits/valid.csv \
  --output-dir outputs/autogreen_macbert
```

The model jointly optimizes:

- class-weighted cross entropy for the three-class main task;
- binary cross entropy for `mixed_flag`;
- multi-label binary cross entropy for the nine action elements.

### 5. Sentence-level prediction

```bash
python scripts/predict_sentences.py \
  --config configs/default.yaml \
  --checkpoint outputs/autogreen_macbert/best_model.pt \
  --input outputs/candidates.csv \
  --output outputs/predictions.csv
```

### 6. Build firm-year TGSO

```bash
python scripts/build_tgso.py \
  --predictions outputs/predictions.csv \
  --output outputs/tgso.csv \
  --trigger-threshold 1
```

This step computes:

- `GPR`: green presence ratio;
- `SGS`: substantive green strength;
- `SYM`: symbolic green strength;
- `ACT`: action coverage;
- `TGSO`: first principal component of standardized `GPR`, `SGS`, reversed `SYM`, and `ACT`;
- `TGSO_equal_weight`: robustness alternative using equal weights.

### 7. Run panel regression validation

```bash
python scripts/run_panel_regression.py \
  --panel data/examples/panel_data.csv \
  --tgso outputs/tgso.csv \
  --output outputs/regression_results.txt
```

The regression module supports:

- policy sensitivity of `TGSO` and `Wind_E`;
- lagged association between `TGSO` and `E_main`;
- equal-weight TGSO robustness;
- placebo policy-year robustness.

## Baseline models

The repository also includes TextCNN and BiLSTM with attention baselines. They are implemented for comparison under the same data split.

```bash
python scripts/train_baseline.py \
  --config configs/default.yaml \
  --model textcnn \
  --train-file outputs/splits/train.csv \
  --valid-file outputs/splits/valid.csv \
  --output-dir outputs/textcnn
```

```bash
python scripts/train_baseline.py \
  --config configs/default.yaml \
  --model bilstm_attention \
  --train-file outputs/splits/train.csv \
  --valid-file outputs/splits/valid.csv \
  --output-dir outputs/bilstm_attention
```

## Notes on reproducibility

- The example files are small and only validate the pipeline structure.
- Report-level PDF parsing is intentionally separated from the core pipeline because real disclosure PDFs differ substantially in layout quality. The pipeline expects already extracted report text in CSV format.
- For the paper-scale experiment, replace the example CSV files with the full disclosure corpus and labeled sentence dataset.
- Model quality depends on the availability of the pretrained MacBERT checkpoint specified in `configs/default.yaml`.

## License

MIT License.
