# Customer Churn Prediction

## 📌 Project Overview
This project focuses on predicting **customer churn** in a telecommunications company using supervised machine learning models.  
Churn prediction helps businesses identify at-risk customers and implement strategies to improve retention.  

This project was developed as part of the **SaiKet Systems Internship Program**.

---

## 🗂 Dataset
- **Source:** Telco Customer Churn dataset  
- **Rows:** ~7,000 customers  
- **Target:** `Churn` (1 = churn, 0 = not churn)  
- **Class Distribution:**  
  - No churn (0): 5174 (~73.5%)  
  - Churn (1): 1869 (~26.5%)  
  → Imbalanced dataset

---

## 🔄 Data Preprocessing
1. **Dropped irrelevant column:** `customerID`  
2. **Handled missing values:**  
   - Converted `TotalCharges` to numeric  
   - Filled missing numeric values with median  
3. **Encoding:** One-hot encoding for categorical variables  
4. **Scaling:** StandardScaler for numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`)  
5. **Imbalance Handling:**  
   - `class_weight="balanced"` for Logistic Regression, RandomForest, DecisionTree, and SVC  
   - `scale_pos_weight` for XGBoost  

---

## 🎯 Feature Selection
- **Kept (important features):**  
  `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`,  
  `InternetService`, `OnlineSecurity`, `TechSupport`, `OnlineBackup`, `DeviceProtection`  

- **Dropped:**  
  `customerID`  

- **Optional (weak features):**  
  `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `StreamingTV`, `StreamingMovies`, `MultipleLines`  

---

## ⚙️ Models and Hyperparameter Tuning
Models were tuned with **GridSearchCV** (5-fold Stratified cross-validation) to maximize **F1-score (positive class)**.

### 1️⃣ Logistic Regression
**Best Params:**  
```python
{'C': 1, 'penalty': 'l2', 'solver': 'liblinear', 'class_weight': 'balanced'}
