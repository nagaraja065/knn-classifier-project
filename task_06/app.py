# Cell 1: imports & settings
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
import joblib

sns.set_theme(style="whitegrid")
%matplotlib inline

os.makedirs("outputs", exist_ok=True)
RANDOM_STATE = 42
# Cell 2: load dataset (Iris)
data = load_iris(as_frame=True)
X = data.data
y = data.target
feature_names = X.columns.tolist()
target_names = data.target_names.tolist()

print("Shape:", X.shape)
X.head()
# Cell 3: quick EDA
print("Class distribution:\n", pd.Series(y).value_counts(normalize=True))
display(X.describe().T)
# Cell 4: train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print("Train:", X_train.shape, "Test:", X_test.shape)
# Cell 4: train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print("Train:", X_train.shape, "Test:", X_test.shape)
# Cell 5: normalization with StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "outputs/scaler.joblib")
# Cell 6: baseline KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)
print("Test accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("KNN (k=3) Confusion Matrix")
plt.savefig("outputs/knn_cm_k3.png", dpi=150)
plt.show()
# Cell 7: evaluate different k values (odd ks)
ks = list(range(1, 26, 2))
train_scores = []
test_scores = []

for k in ks:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    train_scores.append(model.score(X_train_scaled, y_train))
    test_scores.append(model.score(X_test_scaled, y_test))

plt.figure(figsize=(8,5))
plt.plot(ks, train_scores, label='Train accuracy', marker='o')
plt.plot(ks, test_scores, label='Test accuracy', marker='o')
plt.xlabel('k (n_neighbors)')
plt.ylabel('Accuracy')
plt.title('K vs Accuracy (Train & Test)')
plt.legend()
plt.grid(True)
plt.savefig("outputs/knn_k_vs_accuracy.png", dpi=150)
plt.show()
# Cell 8: GridSearchCV for k with 5-fold CV
param_grid = {'n_neighbors': ks}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
gs = GridSearchCV(KNeighborsClassifier(), param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
gs.fit(X_train_scaled, y_train)

print("Best k (CV):", gs.best_params_, "Best CV score:", gs.best_score_)
best_knn = gs.best_estimator_

# Evaluate on test set
y_pred_best = best_knn.predict(X_test_scaled)
print("Test accuracy (best k):", accuracy_score(y_test, y_pred_best))
print(classification_report(y_test, y_pred_best))
# Cell 9a: Decision boundary using two selected features (e.g., sepal length & sepal width)
feat1, feat2 = 0, 1   # index of features to plot; adjust as needed
X2 = X.iloc[:, [feat1, feat2]].values
X2_train, X2_test = X2[X_train.index], X2[X_test.index]  # align indices
scaler2 = StandardScaler().fit(X2_train)
X2_train_s = scaler2.transform(X2_train)
X2_test_s = scaler2.transform(X2_test)

k_plot = gs.best_params_['n_neighbors']
model2 = KNeighborsClassifier(n_neighbors=k_plot).fit(X2_train_s, y_train)

# create mesh
x_min, x_max = X2_train_s[:,0].min() - 1, X2_train_s[:,0].max() + 1
y_min, y_max = X2_train_s[:,1].min() - 1, X2_train_s[:,1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
Z = model2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='Accent')
scatter = plt.scatter(X2_train_s[:,0], X2_train_s[:,1], c=y_train, edgecolor='k', cmap='Accent')
plt.xlabel(feature_names[feat1] + " (scaled)")
plt.ylabel(feature_names[feat2] + " (scaled)")
plt.title(f"Decision boundary (k={k_plot}) — features: {feature_names[feat1]}, {feature_names[feat2]}")
plt.legend(handles=scatter.legend_elements()[0], labels=target_names)
plt.savefig("outputs/knn_decision_boundary_two_features.png", dpi=150)
plt.show()