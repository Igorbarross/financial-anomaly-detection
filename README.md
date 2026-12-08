# Financial Transaction Anomaly Detection

### Risk Scoring V4 — a temporal, behavior-aware approach to credit card fraud detection

This project develops a supervised fraud detection system that combines historical statistical risk estimates with machine learning and customer-level behavioral features. Rather than treating every unusual transaction as fraudulent, the model learns which combinations of transaction characteristics and deviations from previous spending behavior are associated with fraud.

The final architecture, **Risk Scoring V4**, is designed to prioritize fraud detection while controlling false alerts. Its performance is evaluated on a chronologically separated test dataset, with model parameters and decision thresholds fixed before test evaluation.

| Independent test transactions | Fraud recall | Precision | Average precision |
| :---: | :---: | :---: | :---: |
| **555,719** | **90.54%** | **60.18%** | **89.21%** |

> The dataset contains simulated transactions. These results describe the original project's independent test experiment, not performance in a live banking environment.

## 1. Project overview

Financial fraud detection is an imbalanced classification problem: fraudulent transactions represent a small fraction of the total, but failing to detect them can have significant consequences. Conversely, incorrectly flagging legitimate transactions increases investigation workload and can disrupt customers.

The central question of this project is:

**Can historical transaction risk and recent customer behavior be combined to detect more fraudulent transactions without generating an excessive number of false alerts?**

The project objectives are to:

- Identify transaction characteristics and behavioral patterns associated with fraud.
- Build a risk score that captures relationships between multiple transaction attributes.
- Use only information available before the transaction when constructing historical features.
- Prioritize recall while accounting for precision and false alerts.
- Assess temporal stability and generalization on an independent test set.
- Provide a reproducible implementation through documented notebooks, reusable Python modules, and pinned dependencies.

## 2. Dataset and evaluation design

The data comes from the Kaggle [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection), version 1 (`kartik2112/fraud-detection/versions/1`). The dataset contains simulated credit card transactions labeled as legitimate (`0`) or fraudulent (`1`).

| Dataset | Transactions | Fraudulent transactions | Fraud rate |
| --- | ---: | ---: | ---: |
| Development (`fraudTrain.csv`) | 1,296,675 | 7,506 | 0.579% |
| ↳ Training (first 80%) | 1,037,340 | 5,968 | 0.575% |
| ↳ Validation (last 20%) | 259,335 | 1,538 | 0.593% |
| Independent test (`fraudTest.csv`) | 555,719 | 2,145 | 0.386% |

The development file is sorted chronologically and divided into training and validation sets. The training partition is further divided into five consecutive blocks for risk estimation, interaction selection, model fitting, hyperparameter tuning, and threshold calibration.

The validation partition was used during research to investigate errors and guide feature design. It is therefore a **development validation set**, not a fully untouched estimate of final performance. The separate test file is the primary reference for final evaluation.

The decrease in fraud prevalence from development to test is particularly relevant: precision can decline when the positive class becomes rarer, even when discrimination remains strong.

## 3. Exploratory data analysis

The initial analysis examined data quality, class imbalance, transaction amounts, merchant categories, time of day, day of week, demographic and geographical attributes. Subsequent diagnostics investigated customer-level historical behavior and classification errors.

The most relevant findings were:

| Observation | Modeling implication |
| --- | --- |
| Fraud accounted for less than 1% of transactions. | Accuracy alone is not a meaningful objective. Use recall, precision, F2 and average precision. |
| Fraudulent and legitimate transactions had different amount distributions, but the distributions overlapped. | Transaction amount is useful, but insufficient as a standalone fraud rule. |
| Fraud rates varied by merchant category and time of day, with elevated risk during late-night hours. | Combine transaction attributes rather than relying on independent indicators. |
| A transaction's amount relative to a card's previous spending can be informative. | Construct customer-specific historical features. |
| Age and geographical variables offered limited incremental benefit in the tested extended model. | Prioritize transactional and behavioral predictors in the final architecture. |

The original development dataset had no missing values or exact duplicate rows in the initial checks. Historical features may nonetheless be missing when a card has insufficient previous activity. Unusual transaction values were not removed simply for being outliers, because they could contain the very signals the model is intended to identify.

See [Exploratory Data Analysis](notebooks/01_exploratory_analysis.ipynb) for the analysis and visualizations.

## 4. Methodological evolution

The final solution was developed through iterative experimentation rather than choosing a complex model at the outset. The exploratory models are documented here to explain the decisions behind V4; their separate training notebooks are not required to reproduce the final architecture.

| Stage | Approach | Development finding and decision |
| --- | --- | --- |
| Baseline | Isolation Forest | Unsupervised anomaly detection provided a useful benchmark, but atypical transactions were not necessarily fraudulent. The optimized configuration achieved an AP of 0.1652 and an F1 of 0.3368 on validation. |
| Risk Scoring V1 | Smoothed historical fraud rates, manually designed interactions and logistic regression | Incorporating known fraud labels and interactions produced a substantial improvement (validation AP: 0.8626). The manual selection of interactions motivated a more systematic approach. |
| Risk Scoring V2 | Automated interaction selection and L1-regularized logistic regression | The behavioral model achieved validation AP of 0.8671. Adding contextual factors reduced AP to approximately 0.8440, supporting the behavioral feature set. |
| Hybrid experiment | Combine the risk model with Isolation Forest using an OR decision rule | The combination increased false alerts disproportionately to the additional frauds detected. It was not retained. |
| Risk Scoring V3 | Separate decision-tree filters for missed fraud and false alerts | No tested filter configuration improved both precision and recall on the internal calibration data under the imposed constraints. The filters were not retained. |
| **Risk Scoring V4** | **Statistical base risk plus a continuous behavioral correction** | **Recent transaction history was incorporated directly into the score through a second logistic model, rather than imposing separate hard classification rules.** |

### Why move from anomaly detection to supervised risk scoring?

Isolation Forest is a reasonable starting point when fraud labels are unavailable or when the objective is to discover unusual behavior. Here, however, the dataset includes reliable simulated labels. A large transaction can be unusual but legitimate, and a low-value fraud can resemble routine spending. Supervised learning makes it possible to distinguish these cases using the relationship between observed patterns and fraud labels.

Logistic regression was chosen for the final architecture because its coefficients are inspectable, it supports regularization and class weighting, and it can operate on engineered risk factors. The nonlinear relationships are represented through discretized variables, interactions, and transformed behavioral features rather than requiring a black-box model.

### How error analysis motivated V4

Analysis of false negatives and false positives revealed that the original risk score was particularly dependent on amount-related interactions. Some missed frauds had low amounts or appeared compatible with a card's long-term average, while some high-value legitimate transactions were flagged.

To investigate this, comparable cases and controls were grouped by category, amount range, and time period. Logistic regression contributions were inspected alongside recent spending and transaction frequency. This motivated the inclusion of short-term behavioral history and merchant/category familiarity. The findings were exploratory associations, not evidence of causal effects.

## 5. Final architecture — Risk Scoring V4

The final model has two connected supervised components: a statistical interaction-based risk model and a behavioral correction model. Together they produce one continuous score and one final classification threshold.

```mermaid
flowchart TD
    A[Chronologically ordered transactions] --> B[Strictly prior card history]
    B --> C[Risk factors and interactions]
    C --> D[Smoothed historical fraud rates]
    D --> E[Regularized logistic base model]
    B --> F[Recent spending and frequency]
    B --> G[Category and merchant familiarity]
    E --> H[Base score in logit scale]
    F --> I[Behavioral correction]
    G --> I
    H --> I
    I --> J[Final V4 risk score]
    J --> K{Fixed F2-based threshold}
    K -->|At or above| L[Fraud alert]
    K -->|Below| M[No alert]
```

### 5.1 Historical feature engineering

The architecture combines information about the current transaction with information available from prior transactions for the same card.

| Feature group | Variables / information |
| --- | --- |
| Current transaction | Amount, merchant category, merchant, hour and day of week |
| Accumulated card history | Previous transaction count, average previous amount, time since previous transaction, current amount relative to historical mean |
| Recent frequency | Transaction counts over the previous 1 hour, 24 hours and 7 days |
| Recent spending | Total amounts spent over the previous 1 hour, 24 hours and 7 days |
| Recent amount deviation | Current amount relative to the previous 7-day mean |
| Category familiarity | Previous count in the same category and current amount relative to its historical category mean |
| Merchant familiarity | Previous count at the same merchant and a new-merchant indicator |

For an event at time `t`, historical features are derived from events with timestamps strictly earlier than `t`. The current transaction and simultaneous transactions are excluded. The card identifier is a grouping key, not a direct model predictor.

### 5.2 Statistical risk estimation and interaction selection

Numerical risk factors are discretized into intervals, then combined with categorical attributes to capture joint patterns such as amount × category × hour.

The original candidate search evaluates 377 individual, pairwise and three-way combinations across 13 factors. The final base model retains the nine behavioral factors, the 20 highest-ranked behavioral pairs and the 15 highest-ranked behavioral triples (44 factors in total). Contextual candidates are included in the ranking procedure for reproducibility, but no separate contextual model is trained in the final notebook.

For a group or interaction `g`, the smoothed fraud rate is:

```math
\widehat{p}_g = \frac{f_g + \alpha p_0}{n_g + \alpha}
```

where `f_g` is the number of fraudulent transactions in the group, `n_g` is its support, `p_0` is the fraud prevalence in the historical estimation window, and `α = 100` is the smoothing strength.

The risk feature is the log-relative risk:

```math
r_g = \log\left(\frac{\widehat{p}_g}{p_0}\right)
```

Positive values indicate higher estimated risk than the historical baseline. Groups with fewer than 30 observations receive a neutral risk of zero, limiting the influence of sparse combinations. Candidate interactions are ranked by average precision using an early chronological evaluation block, rather than the independent test data.

### 5.3 Temporal base model

The first supervised component is a class-weighted, L1-regularized logistic regression. The risk tables for each training block are fitted using earlier blocks, then applied to the subsequent block.

Regularization is selected from `C ∈ {0.001, 0.01, 0.1}` using average precision on a later training block. The final base model is refitted on its available training examples, and the final risk tables are estimated using the training partition only.

Temporal out-of-fold (OOF) base scores are also generated from models fitted on earlier blocks, with fixed `C = 0.01`. These scores are used to train the correction layer instead of using predictions from a base model fitted on the same observations.

### 5.4 Behavioral correction

The second component learns a revised score from the base model's logit and 11 additional behavioral features. The pipeline consists of:

1. Clip the base score to avoid infinite logits, then transform it to log-odds scale.
2. Apply `log1p` to nonnegative historical features, except the binary new-merchant indicator.
3. Apply median imputation with missingness indicators, followed by standard scaling.
4. Train a class-weighted logistic regression with L2 regularization.

Regularization is selected from `C ∈ {0.001, 0.01, 0.1, 1, 10}` based on average precision in a separate chronological tuning block. The correction model is refitted on its fitting and tuning blocks, and its decision threshold is selected on the final training block.

This continuous correction allows recent behavior to raise or lower the final score without relying on rigid, independent specialist filters.

### 5.5 Threshold calibration and fraud detection objective

With such a rare positive class, maximizing accuracy would favor predicting almost every transaction as legitimate. This project instead uses **F2-score** as the threshold-selection objective:

```math
F_2 = \frac{5PR}{4P+R}
```

where `P` is precision and `R` is recall. F2 gives recall greater weight than precision, reflecting the aim of reducing missed fraud while still penalizing false alerts.

Average precision (AP) summarizes precision-recall ranking performance across thresholds. ROC-AUC is reported as a complementary discrimination metric; a high ROC-AUC alone does not guarantee acceptable fraud alert precision.

The selected threshold is frozen before independent test evaluation. Because the logistic models use balanced class weights, their outputs should be interpreted as **risk scores**, not necessarily calibrated real-world fraud probabilities.

## 6. Temporal validation and reproducibility checks

The model includes explicit audits rather than relying on performance metrics alone.

- Verify chronological ordering, unique transaction identifiers, and separation between training, validation and test.
- Check score alignment, finite values and completeness of temporal predictions.
- Independently recompute historical features for a deterministic sample of transactions, including first observations and simultaneous transactions.
- Evaluate performance across four consecutive validation periods using the fixed threshold.
- Reconstruct the validation scores from the frozen model components and verify numerical agreement with the original predictions before evaluating the independent test.

In the original development experiment, the historical-feature audit covered 640 transactions and 8,960 feature checks, with no discrepancies reported. Recall across the four validation periods ranged from approximately 91.7% to 94.0%.

The independent test uses the earlier development transactions as unlabeled behavioral history, together with strictly prior test transactions. Fraud labels from the test set are used for evaluation, not feature estimation, model fitting, or threshold tuning.

These controls reduce temporal leakage risk. They do not constitute a formal proof of generalization: interaction selection is not fully nested inside every OOF fold, and the OOF base scores used for correction training come from earlier models rather than the final refitted base model.

## 7. Results

### 7.1 Final model performance

The following values are the recorded results of the original V4 development and independent test experiments (rounded).

| Metric | Development validation | Independent test |
| --- | ---: | ---: |
| Precision | 70.78% | **60.18%** |
| Recall | 92.59% | **90.54%** |
| F1-score | 80.23% | **72.30%** |
| F2-score | 87.21% | **82.24%** |
| Average precision | 93.38% | **89.21%** |
| ROC-AUC | 99.89% | **99.84%** |

<p align="center">
  <img src="reports/figures/risk_scoring_v4_test.png" alt="Risk Scoring V4 precision-recall curves and independent test confusion matrix" width="100%">
</p>

*The figure is generated by the final notebook and shows validation and independent test precision-recall curves together with the test confusion matrix.*

### 7.2 Independent test confusion matrix

| Actual class / predicted class | No alert | Fraud alert |
| --- | ---: | ---: |
| Legitimate | 552,289 (TN) | 1,285 (FP) |
| Fraudulent | 203 (FN) | 1,942 (TP) |

The model detected **1,942 of 2,145 fraudulent transactions** and generated 3,227 total alerts, equivalent to approximately 0.58% of all test transactions. Of those alerts, 60.18% were actual frauds. Approximately 0.23% of legitimate transactions were incorrectly flagged.

### 7.3 Contribution of the behavioral correction

The original comparison with the temporally calibrated V2 base architecture demonstrates the contribution of the correction layer on the same independent test set.

| Metric | V2 base score | V4 complete architecture |
| --- | ---: | ---: |
| Precision | 49.77% | **60.18%** |
| Recall | 85.13% | **90.54%** |
| F2-score | 74.54% | **82.24%** |
| Average precision | 79.70% | **89.21%** |
| Detected frauds | 1,826 | **1,942** |
| Missed frauds | 319 | **203** |
| False alerts | 1,843 | **1,285** |

Compared with the base architecture, V4 detected **116 additional frauds** and produced **558 fewer false alerts**, a reduction of approximately 30.3% in false alerts. This is a meaningful improvement in the simulated evaluation, rather than merely increasing recall by lowering the decision threshold.

The earlier experiments and their comparison metrics are retained here as historical development results; running the public final notebook does not require retraining the discarded models.

## 8. Repository structure

```text
financial-anomaly-detection/
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_risk_scoring_v4.ipynb
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── feature_engineering.py
│   ├── risk_scoring.py
│   └── evaluation.py
├── models/
│   └── risk_scoring_v4.joblib
├── reports/
│   └── figures/
│       └── risk_scoring_v4_test.png
├── data/                         # Created locally; not tracked
│   ├── raw/
│   └── processed/
├── .gitignore
├── requirements.txt
└── README.md
```

The notebooks present the analysis and model workflow. Reusable implementation details are separated into Python modules:

| Module | Responsibility |
| --- | --- |
| [`download_data.py`](src/download_data.py) | Retrieve the versioned Kaggle dataset. |
| [`feature_engineering.py`](src/feature_engineering.py) | Calculate accumulated and recent card history. |
| [`risk_scoring.py`](src/risk_scoring.py) | Estimate risk factors, select interactions, generate temporal scores, and fit the correction model. |
| [`evaluation.py`](src/evaluation.py) | Evaluate metrics, audit history, reconstruct scores, run the independent test, and export model artifacts and figures. |

## 9. Reproducing the project

The project was developed using Python 3.13 and the dependencies pinned in [`requirements.txt`](requirements.txt). The following commands assume the repository has been downloaded or cloned and the terminal is at its root.

### 9.1 Create an isolated environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a Python 3.13 interpreter when creating the environment for the closest match to the original setup.

### 9.2 Download the dataset

```bash
python src/download_data.py
```

The download script retrieves the versioned dataset into `data/raw/`. Confirm that `fraudTrain.csv` and `fraudTest.csv` are present. Network access to Kaggle is required; authenticate if the dataset service requests it.

Raw and intermediate datasets are excluded from version control. No manually generated experimental score files are required by the final model.

### 9.3 Execute the notebooks

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory and select the newly created Python environment as the kernel. Alternatively, open them in VS Code with the Python and Jupyter extensions.

1. Run [`01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb) to reproduce the exploratory analysis.
2. Run [`02_risk_scoring_v4.ipynb`](notebooks/02_risk_scoring_v4.ipynb) from a fresh kernel to reproduce feature engineering, training, calibration, auditing, and independent test evaluation.

The V4 notebook is self-contained with respect to the exploratory notebook: it loads the raw data and imports the required modules directly. Training requires sufficient memory for the full dataset and candidate interaction search.

### 9.4 Generated outputs

- `models/risk_scoring_v4.joblib`: the serialized model bundle, including the base and correction models, risk tables, categorical vocabularies, binning configuration, selected features and classification thresholds.
- `reports/figures/risk_scoring_v4_test.png`: precision-recall curves and the independent test confusion matrix.
- Notebook outputs: evaluation tables, tuning results, coefficients and temporal audit results.

The model bundle is regenerated when running the final notebook and is not a standalone prediction service. Scoring new transactions also requires consistent feature engineering and prior card history. Load Joblib artifacts only from trusted sources.

## 10. Limitations and future work

- **Synthetic data:** the simulated fraud patterns may differ substantially from real financial activity and evolving fraud strategies.
- **Temporal generalization:** performance is measured on one independent future dataset; additional time-based backtests would strengthen the evidence.
- **OOF and development selection:** interaction selection and feature design were not nested in a complete outer validation loop. The independent test remains the key reported evaluation.
- **Operational realism:** the history calculation assumes earlier transaction records are available, and the statistical risk tables assume historical labels are available for model training. Real fraud labels can be delayed or incomplete.
- **Risk calibration and costs:** F2 is a useful statistical objective, but does not incorporate transaction-specific loss, investigation costs or review capacity. Probability calibration and cost-sensitive thresholding are possible extensions.
- **Deployment and governance:** the project does not implement a real-time scoring service, drift monitoring, fairness assessment, or a production model retraining policy.

Potential next steps include evaluation on additional datasets, nested temporal model selection, benchmarking against stronger supervised baselines under identical validation conditions, and deployment-oriented testing with point-in-time feature storage and operational constraints.

## 11. Conclusion

Risk Scoring V4 demonstrates how a fraud detection model can progress from generic anomaly detection to a supervised, behavior-aware risk architecture. Statistical risk estimates capture relationships between transaction attributes, while recent spending and familiarity signals provide additional information about the card's behavior.

The final independent test achieved 90.54% fraud recall, 60.18% precision and 89.21% average precision. The results support the value of combining historical risk interactions with recent behavioral information in this simulated dataset, while the temporal evaluation design and modular implementation establish a foundation for further research and reproducible development.
