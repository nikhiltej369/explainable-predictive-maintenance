# Explainable Predictive Maintenance using Machine Learning

## Project Objective

Develop a machine learning-based predictive maintenance classification system that analyzes industrial operating conditions and identifies machine records associated with potential failure.

The project compares classical ensemble learning algorithms, evaluates performance under class imbalance, and integrates explainability techniques to understand model predictions.

**Dataset:** AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository.

## Key Features

- Dataset inspection and failure-class distribution analysis.
- Data preprocessing using imputation, feature scaling, and one-hot encoding.
- Class imbalance analysis.
- Random Forest and XGBoost model comparison.
- Stratified training, validation, and test split.
- Model selection based on failure-class recall.
- Evaluation using precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Confusion matrix and model comparison reports.
- SHAP-based model explainability.
- Streamlit dashboard for individual machine-record predictions.

## Dataset and Feature Selection

The AI4I 2020 dataset contains 10,000 records and 14 original columns.

The target variable is `Machine failure`.

The model uses five sensor measurements and machine type:

- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
- Machine Type

### Data Leakage Prevention

The failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, and `RNF`) describe specific failure outcomes. They are excluded from the input features to avoid target leakage.

`UDI` and `Product ID` are also excluded because they are identifiers rather than operating measurements.

## Methodology

### 1. Data Preprocessing
- Missing-value handling using median and mode imputation.
- Numerical feature scaling.
- Categorical feature encoding using one-hot encoding.
- Stratified data splitting.

### 2. Model Development

Two ensemble learning algorithms are compared:

- Random Forest
- XGBoost

### 3. Model Selection

The dataset is divided into:

- Training set: 60%
- Validation set: 20%
- Test set: 20%

The model is selected using failure-class recall on the validation set. The selected model is then refitted using the combined training and validation data and evaluated on the untouched test set.

### 4. Evaluation

Performance is measured using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

### 5. Explainability

SHAP (SHapley Additive exPlanations) is used to examine feature contributions to the trained model's predictions.

## Results

The dataset contains 10,000 records, with a machine failure rate of 3.39%, indicating significant class imbalance.

**Selected model: XGBoost**

| Test metric | Result |
|---|---:|
| Accuracy | 97.05% |
| Precision | 54.29% |
| Recall | 83.82% |
| F1-score | 65.90% |
| ROC-AUC | 97.21% |
| PR-AUC | 81.65% |

The model achieved 83.82% failure-class recall on the held-out test set. This indicates that it identified a substantial proportion of failure-labelled records, although false-positive predictions remain an important consideration.

## Streamlit Dashboard

The application provides an interface for entering machine operating conditions and obtaining a model-based failure classification.

The dashboard displays an estimated failure score and classifies the input using a decision threshold of 0.50.

Run the application using:

```bash
python -m streamlit run app.py
```

## Project Structure

```text
Predictive_Maintenance_Project/
│
├── data/
│   └── ai4i2020.csv
│
├── models/
│   └── predictive_maintenance_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── validation_model_comparison.csv
│   ├── final_test_metrics.csv
│   ├── final_confusion_matrix.png
│   └── shap_summary.png
│
├── src/
│   ├── config.py
│   ├── data_utils.py
│   ├── train.py
│   └── explain.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Create the environment

```bash
conda create -n predictive_ml python=3.10 -y
conda activate predictive_ml
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the AI4I 2020 dataset from:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Place `ai4i2020.csv` inside the `data/` directory.

### 4. Train and evaluate

```bash
python src/train.py
```

### 5. Generate SHAP explanations

```bash
python src/explain.py
```

### 6. Launch the dashboard

```bash
python -m streamlit run app.py
```

## Limitations

- The AI4I 2020 dataset is synthetic; performance on this dataset does not establish real-world industrial performance.
- The model classifies records based on operating conditions; it does not estimate the exact time remaining before machine failure.
- The displayed failure score is not necessarily a calibrated real-world probability.
- Model predictions should support, not replace, engineering inspection and industrial safety procedures.

## Future Improvements

1. Cross-validation and systematic hyperparameter optimization.
2. Decision-threshold tuning using validation data.
3. Individual prediction explanations using SHAP.
4. Probability calibration analysis.
5. Evaluation on real industrial sensor data.
6. Unit testing and experiment tracking.

## Technologies Used

Python | Pandas | NumPy | Scikit-learn | XGBoost | SHAP | Matplotlib | Streamlit | Joblib
