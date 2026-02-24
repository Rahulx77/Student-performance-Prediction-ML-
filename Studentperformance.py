# Algorithm: Linear Regression & Logistic Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, confusion_matrix,
    classification_report, roc_curve, auc
)

# 1. LOAD DATASET
data = pd.read_csv(r"C:\Users\SyKEHUNK\Desktop\Ml model and dataset\student\student-mat.csv", sep=";")

# 2. RENAME & CONVERT MARKS TO 100 SCALE 
data = data.rename(columns={"G1": "First_year", "G2": "Second_year", "G3": "Final_year"})

data["First_year"] *= 5
data["Second_year"] *= 5
data["Final_year"] *= 5

# Create Pass/Fail Label (Pass if >= 40)
data["Pass"] = data["Final_year"].apply(lambda x: 1 if x >= 40 else 0)

# 3. PREPROCESSING SETUP
X = data.drop(["Final_year", "Pass"], axis=1)
y_reg = data["Final_year"]
y_clf = data["Pass"]

categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# 4. DATA SPLITTING (80% Train, 20% Test)
X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
X_train_c, X_test_c, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)

# 5. LINEAR REGRESSION (For Mark Prediction)
reg_model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("regressor", LinearRegression())
])

reg_model.fit(X_train, y_train_reg)
reg_preds = reg_model.predict(X_test)

print("\n=========== Linear Regression Results ===========")
print("RMSE:", round(np.sqrt(mean_squared_error(y_test_reg, reg_preds)), 2))
print("R2 Score:", round(r2_score(y_test_reg, reg_preds), 3))

# 6. LOGISTIC REGRESSION (For Classification / Pass-Fail)
clf_model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression())
])

clf_model.fit(X_train_c, y_train_clf)
clf_preds = clf_model.predict(X_test_c)

print("\n=========== Classification Results (Pass/Fail) ===========")
print("Accuracy:", round(accuracy_score(y_test_clf, clf_preds), 3))
print("\nClassification Report:\n", classification_report(y_test_clf, clf_preds))

# --- SEPARATE VISUALIZATIONS ---

# Plot 1: Actual vs Predicted (Linear Regression)
plt.figure(figsize=(7, 5))
plt.scatter(y_test_reg, reg_preds, color='blue', alpha=0.5)
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()

# Plot 2: Confusion Matrix with TP, TN, FP, FN labels (numbers + names)
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test_clf, clf_preds)
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Greens)
plt.title("Confusion Matrix: Pass vs Fail")
plt.colorbar()
plt.xticks([0, 1], ["Fail (<40)", "Pass (≥40)"])
plt.yticks([0, 1], ["Fail (<40)", "Pass (≥40)"])

# TP, TN, FP, FN mapping
labels_map = np.array([["TN", "FP"], ["FN", "TP"]])

# Add numbers + labels in each cell
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, f"{cm[i, j]}\n({labels_map[i, j]})", 
                 ha="center", va="center", color="black", fontsize=12)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()

# Plot 3: Pass / Fail Distribution Bar Graph (With Numbers on Top)
counts = data["Pass"].value_counts()
labels = ["Pass (≥40)", "Fail (<40)"]
values = [counts[1], counts[0]] # 1 = Pass, 0 = Fail

plt.figure(figsize=(7, 5))
bars = plt.bar(labels, values, color=['#4CAF50', '#F44336'])

# Adding the labels on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 3, int(yval), 
             ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.title("Total Student Pass/Fail Distribution")
plt.ylabel("Number of Students")
plt.ylim(0, max(values) + 50) 
plt.show()

# Plot 4: ROC Curve and AUC (Classification Ability)
# Get the probability scores for the "Pass" class
y_probs = clf_model.predict_proba(X_test_c)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test_clf, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()

print(f"Area Under the Curve (AUC): {round(roc_auc, 3)}")