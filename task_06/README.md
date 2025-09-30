# Task 06 – K-Nearest Neighbors (KNN) Classification

## 📌 Overview
This project applies the **K-Nearest Neighbors (KNN)** algorithm to a classification dataset (Iris by default, but easily adaptable to others).  
The goal is to explore how different values of **k** affect performance, visualize decision boundaries, and evaluate model accuracy using cross-validation and test sets.

---

## 🔹 Objectives
- Load and preprocess the dataset (including normalization).  
- Train and evaluate a baseline **KNN classifier**.  
- Explore how accuracy changes for different values of **k**.  
- Use **cross-validation** to select the best k.  
- Visualize decision boundaries (2D features and PCA-reduced space).  
- Save results, plots, and the trained model.  

---

## 🔹 Steps in the Notebook
1. **Data Loading** – load the Iris dataset (`sklearn.datasets`) or custom CSV.  
2. **Exploratory Data Analysis** – check class balance and feature ranges.  
3. **Preprocessing** – apply **StandardScaler** to normalize features.  
4. **Model Training** – baseline KNN with k=3.  
5. **Model Tuning** – sweep k=1…25 and use GridSearchCV for best k.  
6. **Evaluation** – classification report, confusion matrix, accuracy scores.  
7. **Visualization** –  
   - Accuracy vs k plot  
   - Confusion matrix heatmap  
   - Decision boundary plots (selected features + PCA)  
8. **Model Saving** – best KNN model stored with `joblib`.  

---

## 🔹 Key Findings
- **Normalization is critical** for KNN — unscaled features degrade accuracy.  
- Small k (like 1) → overfitting; very large k → underfitting.  
- Optimal k (from CV) provides a good balance between bias & variance.  
- Decision boundaries show how KNN separates classes in feature space.  

---

