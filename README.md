# Credit Card Default Prediction  

**LightGBM · Gradient Boosting · Model Evaluation · Parameter Tuning · Feature Selection**

---

## Overview

This project focuses on predicting **credit card customer default** using a variety of machine-learning models and a detailed ablation study.  
The dataset includes customer profile information, past bill statements, and 6 months of repayment behavior.

The analysis proceeds through:

- Baseline model evaluation (default parameters)
- Selection of best initial model
- LightGBM-focused deep analysis
- Parameter tuning via GridSearch
- Feature selection (importance-based)
- Combined tuning + feature selection
- Final model selection with evaluation criteria

---

## Dataset Description

The dataset includes a set of features relevant to credit risk prediction:

### **Basic Features**
- `limit_bal`: Total credit limit
- `sex`: Male / Female
- `education`: Graduate school / University / High school / Others
- `marriage`: Married / Single / Others
- `age`: Customer age

### **Behavioral Features**

- `payment_statement_{month}`  
  - `'Payed duly'`, `'Payment delayed 1 month'` … `'>=9 months delay'`
- `bill_statement_{month}`: Monthly billing amount
- `previous_payment_{month}`: Actual payment amount

### **Target Variable**
- `default_payment_next_month`:  
  - `1`: Default  
  - `0`: Non-default  

---

## 1. Baseline Model Evaluation

The following models were evaluated using **default parameters**:

- Logistic Regression  
- Decision Tree  
- Random Forest  
- XGBoost  
- Gradient Boosting  
- LightGBM (default)

Performance metrics included accuracy, precision, recall, F1 score, and confusion matrix.

### Best Baseline Model: **Gradient Boosting**

Reasons:

- Highest accuracy among baseline models
- Stronger precision and recall compared to other models
- Domain consideration:  
  For credit card default prediction, **false negatives** (predicting non-default when customer actually defaults) must be minimized.
- Confusion matrix showed lowest lower-left quadrant (FN)

---

## 2. Model of Focus: LightGBM

The model selected for deeper exploration and improvement was **LightGBM**, motivated by prior strong performance in competitions and known efficiency in tabular datasets.

---

## 2.1 Parameter Tuning (GridSearchCV)

Hyperparameters tuned:

| Parameter | Values |
|-----------|--------|
| num_leaves | 31, 50, 70 |
| max_depth | -1, 10, 20 |
| learning_rate | 0.01, 0.05, 0.1 |
| n_estimators | 100, 200, 500 |
| min_child_samples | 20, 50, 100 |
| subsample | 0.6, 0.8, 1.0 |

### Rationale Summary

- `num_leaves`: model complexity and overfitting control
- `max_depth`: prevents excessive tree depth
- `learning_rate`: controls contribution of each tree
- `n_estimators`: number of boosting rounds
- `min_child_samples`: helps regularize leaves
- `subsample`: reduces variance and overfitting

### Result
- Test set accuracy significantly improved vs. baseline
- Precision, recall, F1 also improved

---

## 2.2 Feature Selection

- 79 features were evaluated using LightGBM’s feature importance
- Low-importance features were removed
- Remaining features: **54**

### Result
- Accuracy **decreased**
- Likely reasons:
  - Removal of features with subtle interactions
  - No re-tuning after feature reduction (initially)
  - Non-linear relationships harder to capture after deletion

---

## 2.3 Combined: Parameter Tuning + Feature Selection

After performing tuning again on the reduced feature set:

- Some metrics improved relative to using reduced features alone
- But accuracy was still worse compared to tuned model with **all features**

---

## 3. Final Model Selection

### Best Model: **Parameter-tuned LightGBM (without feature removal)**

Reasoning based on four evaluation criteria:

---

### **1) Evaluation Metrics**

- Improvement in all critical metrics vs. baseline:
  - accuracy
  - recall
  - precision
  - F1 score  
- False negatives notably reduced

---

### **2) Explainability**

- Accuracy improved by ~0.0012  
  → Small, but meaningful gain in real-world competition environment  
- Model gained stronger interpretability through stable feature importance ranking

---

### **3) Overfitting Check**

- Train–test gap minimal  
- No signs of strong overfitting  
- Therefore, feature removal (for generalization) not necessary

---

### **4) Computational Complexity**

- GridSearch tuning is costly  
- Feature-selection-only model is faster but inferior in prediction quality  
- Final choice balances accuracy and computation realistically  
- Gradient Boosting from baseline also showed strong performance, but tuned LightGBM surpasses overall
