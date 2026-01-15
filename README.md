# ML Classification Project Report (Binary Classification)

## 1. Problem Statement
We build a supervised machine learning model to classify tumors as **malignant vs benign** using the Breast Cancer Wisconsin (Diagnostic) dataset. The goal is to compare two classification algorithms and select a model based on cross-validation and held-out test performance.

## 2. Dataset
- Source: `sklearn.datasets.load_breast_cancer`
- Samples: 569
- Features: 30 numeric features computed from digitized images of fine needle aspirate (FNA) of breast mass
- Target: binary class (malignant vs benign)

## 3. Preprocessing
- Missing values: handled via `SimpleImputer(strategy="median")` (dataset typically has no missing values, but the pipeline is robust).
- Scaling: `StandardScaler` used for Logistic Regression (scale-sensitive).
- Random Forest uses the imputer but does not require scaling.

## 4. Experimental Setup
- Train/test split: 80/20 with stratification.
- Cross-validation: 5-fold `StratifiedKFold(shuffle=True, random_state=42)`.
- Model selection metric during tuning: ROC-AUC.

### Algorithms Compared
1. Logistic Regression (with scaling)
2. Random Forest (tree-based ensemble)

### Hyperparameter Tuning
- Logistic Regression: regularization strength `C`
- Random Forest: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`

## 5. Evaluation Metrics
Metrics reported on the test set:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

These metrics reflect both threshold-based performance (accuracy/precision/recall/F1) and ranking quality (ROC-AUC).

## 6. Results
After running the notebook, the test metrics are saved to:
- `test_metrics.csv`

Figures saved to:
- `figures/confusion_matrices.png`
- `figures/roc_curves.png`
- `figures/rf_feature_importances.png`
- `figures/lr_coefficients.png`

Include the metrics table here (copy from notebook output or open `test_metrics.csv`).

## 7. Model Selection
We choose the final model by considering:
- Cross-validation ROC-AUC (stability and generalization)
- Test ROC-AUC and F1 (balanced error profile)
- Interpretability (Logistic Regression is more interpretable; Random Forest can capture non-linearities)

In many runs on this dataset, both models achieve strong ROC-AUC; Logistic Regression often performs extremely well due to the dataset’s linear separability after scaling.

## 8. Conclusion and Next Steps
- If the best model is Logistic Regression: prioritize interpretability and simplicity.
- If Random Forest is best: prioritize non-linear modeling and feature interactions.
Next steps could include:
- Calibration curves (reliable probabilities)
- Threshold optimization (maximize recall or precision depending on clinical requirement)
- Additional models (Gradient Boosting / XGBoost) and more extensive tuning
