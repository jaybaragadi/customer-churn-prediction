# Customer Churn Prediction – Machine Learning Project

This project applies predictive analytics and machine learning techniques to identify customers who are likely to churn from a subscription-based service. It includes end-to-end data preprocessing, feature engineering, imbalance handling, model training, threshold optimization, evaluation, and business interpretation.

---

## 1. Project Overview

Customer churn is a critical metric for subscription-based platforms such as telecom, OTT streaming, and SaaS. The objective of this project is to build a machine learning model that can accurately identify customers who are at risk of leaving the service.

Multiple models were evaluated, including:

- Logistic Regression (with class balancing)
- XGBoost (with scale_pos_weight)
- EasyEnsemble Classifier
- Balanced Random Forest
- RUSBoost
- Baseline Gradient Boosting

The dataset was sourced from Kaggle and contains customer behavior, demographics, and subscription attributes.

---

## 2. Repository Structure

```
customer-churn-prediction/
│
├── PredictiveAnalysisForCustomerChurn.ipynb   # Main Jupyter notebook
├── requirements.txt                           # Python dependencies
├── README.md                                  # Documentation
└── data/ (optional, not uploaded to GitHub)   # Local dataset folder
```

---

## 3. Dataset Description

The dataset contains:

- User demographics
- Viewing and usage patterns
- Customer support metrics
- Device and platform attributes
- Payment behaviors
- Churn label (0 = No churn, 1 = Churn)

Class imbalance is high:
- Non-churn: ~82%
- Churn: ~18%

---

## 4. Data Preprocessing

Key preprocessing steps:

- Handling missing values
- Feature scaling using StandardScaler
- One-hot encoding for categorical variables
- Train–validation split
- ColumnTransformer and Pipeline to prevent data leakage

---

## 5. Handling Class Imbalance

To address the highly imbalanced churn dataset, the following techniques were used:

- Logistic Regression with class_weight="balanced"
- XGBoost with scale_pos_weight
- EasyEnsemble Classifier (ensemble of boosted learners on undersampled data)
- Balanced Random Forest
- RUSBoost (Random Undersampling + Boosting)

These improve recall and lead to more business-relevant predictions.

---

## 6. Model Performance Summary

| Model                        | Recall (Churn) | Precision | F1-Score | ROC-AUC |
|------------------------------|----------------|-----------|----------|---------|
| Logistic Regression (balanced) | 0.62–0.70      | 0.32–0.35 | 0.45     | 0.754   |
| XGBoost (scale_pos_weight)     | 0.69           | 0.32      | 0.44     | 0.752   |
| EasyEnsemble                   | 0.68           | 0.31      | 0.43     | 0.748   |
| Balanced Random Forest         | 0.74           | 0.30      | 0.43     | 0.745   |
| Gradient Boosting (baseline)   | 0.08           | 0.57      | 0.15     | 0.751   |

---

## 7. Final Selected Model

### Logistic Regression (balanced) with Threshold Optimization

Default probability threshold (0.50) is not optimal for churn detection. After evaluation across thresholds from 0.10 to 0.85, a threshold of **0.55** was chosen as the optimal business trade-off.

**Final performance at threshold = 0.55:**

- Overall Accuracy: 72.16%
- Churn Recall: 62%
- Churn Precision: 35%
- Churn F1-score: 0.45
- ROC-AUC: 0.754

**Class-wise metrics:**

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Non-churn (0) | 0.90 | 0.74 | 0.81 |
| Churn (1) | 0.35 | 0.62 | 0.45 |

### Confusion Matrix (Threshold = 0.55)

|                 | Predicted 0 | Predicted 1 |
|-----------------|-------------|-------------|
| Actual 0        | 29,685      | 10,236      |
| Actual 1        | 3,340       | 5,497       |

**Key Insights:**

- **True Positives (5,497):** Correctly identified churners who can be targeted for retention
- **False Negatives (3,340):** Churners missed by the model (38% of actual churners)
- **False Positives (10,236):** Non-churners flagged for retention (acceptable marketing cost)
- **True Negatives (29,685):** Correctly identified stable customers

### Why Threshold 0.55 Is Optimal

The model was compared across different thresholds:

| Threshold | Accuracy | Precision | Recall | F1-Score | Business Impact |
|-----------|----------|-----------|--------|----------|-----------------|
| 0.50 | 68% | 0.32 | 0.70 | 0.44 | Too many false positives |
| **0.55** | **72%** | **0.35** | **0.62** | **0.45** | **Optimal balance** |
| 0.60 | 74% | 0.38 | 0.54 | 0.44 | Too many missed churners |

**Threshold 0.55 provides:**
- Significantly improved accuracy (+4% from default)
- Better precision (fewer false alarms)
- Acceptable recall (captures 62% of churners)
- Best cost-benefit ratio for retention campaigns
- Reduced operational costs from false positives

### Model Superiority Comparison

The final tuned Logistic Regression outperforms all other tested models:

| Model | Recall | Precision | F1-Score | Accuracy | Notes |
|-------|--------|-----------|----------|----------|-------|
| **LR @ 0.55** | **0.62** | **0.35** | **0.45** | **72%** | **Best overall** |
| LR @ 0.50 | 0.70 | 0.32 | 0.44 | 68% | Too many false positives |
| XGBoost | 0.69 | 0.32 | 0.44 | 68% | Lower precision |
| Balanced RF | 0.74 | 0.30 | 0.43 | 66% | High false positive rate |
| EasyEnsemble | 0.69 | 0.31 | 0.43 | 67% | Lower F1-score |
| Gradient Boost | 0.08 | 0.57 | 0.15 | 82% | Missed 92% of churners |

**Why This Model Is Recommended:**
- Highest F1-score and accuracy combination
- Improved precision reduces wasted retention efforts
- Balanced trade-off between catching churners and minimizing false alarms
- Interpretable model suitable for business stakeholders
- Cost-effective for real-world deployment

---

## 8. Business Impact

The churn prediction framework enables organizations to:

- Identify high-risk customers early
- Initiate targeted retention strategies
- Reduce revenue loss from cancellations
- Improve customer lifetime value (LTV)
- Personalize outreach and support

---

## 9. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/jaybaragadi/customer-churn-prediction.git
cd customer-churn-prediction
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the notebook

Open and run:

```
PredictiveAnalysisForCustomerChurn.ipynb
```

---

## 10. Technologies Used

- Python
- Pandas, NumPy
- Scikit-Learn
- Imbalanced-Learn
- XGBoost
- Matplotlib, Seaborn
- Jupyter Notebook

---

## 11. Future Enhancements

The project can be extended with:

- SHAP-based feature interpretability
- Hyperparameter tuning using Optuna or GridSearchCV
- Deployment using FastAPI or Flask
- MLflow for experiment tracking
- Streamlit dashboard for business users

---

## 12. Author

**Jaya Sheela Baragadi**

GitHub: [https://github.com/jaybaragadi](https://github.com/jaybaragadi)

Email: [jayasheelabaragadi@gmail.com](mailto:jayasheelabaragadi@gmail.com)

---

## 13. License

This project is released under the MIT License.
