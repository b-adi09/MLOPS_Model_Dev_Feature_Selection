# 🧬 Feature Selection Techniques on the Breast Cancer Diagnostic Dataset

This project implements and compares multiple **feature selection techniques** on the **Breast Cancer Wisconsin Diagnostic Dataset**, followed by model evaluation using Logistic Regression.  
The goal is to identify the most important features contributing to malignant vs benign tumor classification and compare model performance across feature selection methods.

---

## 📌 **Project Objectives**

✔ Perform end-to-end feature selection using 6 different techniques  
✔ Standardize and preprocess the dataset  
✔ Train classification models on selected subsets of features  
✔ Compare model performance (Accuracy, Precision, Recall, F1-Score)  
✔ Visualize feature importances and selection outcomes  

---

## 📂 **Feature Selection Methods Implemented**

### **1️⃣ Variance Threshold**
- Removes features with very low variance  
- Helps remove redundant or constant-value features  

### **2️⃣ Univariate Selection (F-test & Mutual Information)**
- Selects top-k features based on statistical tests  
- F-Test → Linear relation  
- MI → Non-linear dependency  

### **3️⃣ Recursive Feature Elimination (RFE)**
- Uses a model (Extra Trees) to recursively remove least important features  
- Optimizes the best subset automatically  

### **4️⃣ Tree-Based Feature Importance**
- RandomForestClassifier used to compute feature importances  
- SelectFromModel used to extract the most important features  

### **5️⃣ L1 Regularization (L1-SVC)**
- L1 penalty makes weights sparse  
- Selects strong predictors by driving irrelevant coefficients to zero  

---

## 🧪 **Model Evaluation**

Each feature subset is evaluated using:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**

The evaluation is done using a clean function:

```python
evaluate_model_on_features(X, Y)

