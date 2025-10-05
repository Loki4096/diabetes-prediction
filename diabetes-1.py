import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import seaborn as sns

# =============================================================
# 1. LOAD AND CHECK DATA
# =============================================================
df = pd.read_csv("diabetes.csv")
target_col = "Outcome"
feature_cols = [col for col in df.columns if col != target_col]

print("=" * 70)
print("DATA SUMMARY")
print("=" * 70)
print(df.head())
print("\nClass distribution:")
print(df[target_col].value_counts())

# Fix stratify issue if any class has <2 samples
if df[target_col].value_counts().min() < 2:
    print("\n⚠️ Warning: A class has less than 2 samples. Disabling stratify for splitting.")
    stratify_arg = None
else:
    stratify_arg = df[target_col]

# =============================================================
# 2. FEATURE AND TARGET PREPARATION
# =============================================================
X = df[feature_cols].values
y = df[target_col].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=stratify_arg
)

print("\n" + "=" * 70)
print("DATA SPLIT INFO")
print("=" * 70)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")
print(f"Features: {len(feature_cols)} - {', '.join(feature_cols)}")

# =============================================================
# 3. SCALE DATA AND TRAIN MODEL
# =============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# =============================================================
# 4. PREDICTIONS & METRICS
# =============================================================
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)
y_test_proba = model.predict_proba(X_test_scaled)[:, 1]

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred, zero_division=0)
test_recall = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
test_roc_auc = roc_auc_score(y_test, y_test_proba)

print("\n" + "=" * 70)
print("MODEL PERFORMANCE METRICS")
print("=" * 70)
print(f"Accuracy : {test_accuracy:.3f}")
print(f"Precision: {test_precision:.3f}")
print(f"Recall   : {test_recall:.3f}")
print(f"F1-Score : {test_f1:.3f}")
print(f"ROC-AUC  : {test_roc_auc:.3f}")

# =============================================================
# 5. FEATURE IMPORTANCE
# =============================================================
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': model.coef_[0],
    'AbsCoeff': np.abs(model.coef_[0])
}).sort_values('AbsCoeff', ascending=False)

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)
print(feature_importance[['Feature', 'Coefficient']].to_string(index=False))

# =============================================================
# 6. CONFUSION MATRIX & CLASSIFICATION REPORT
# =============================================================
cm = confusion_matrix(y_test, y_test_pred)
print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
print(cm)

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(y_test, y_test_pred, target_names=["No Diabetes", "Diabetes"], zero_division=0))

# =============================================================
# 7. VISUALIZATIONS
# =============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
axes[0, 0].set_title('Confusion Matrix')
axes[0, 0].set_xlabel('Predicted')
axes[0, 0].set_ylabel('Actual')

# Feature Importance
colors = ['red' if x < 0 else 'green' for x in feature_importance['Coefficient']]
axes[0, 1].barh(feature_importance['Feature'], feature_importance['Coefficient'], color=colors)
axes[0, 1].set_title('Feature Importance')
axes[0, 1].set_xlabel('Coefficient Value')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
axes[0, 2].plot(fpr, tpr, color='darkorange', label=f'AUC = {test_roc_auc:.2f}')
axes[0, 2].plot([0, 1], [0, 1], color='navy', linestyle='--')
axes[0, 2].set_title('ROC Curve')
axes[0, 2].set_xlabel('False Positive Rate')
axes[0, 2].set_ylabel('True Positive Rate')
axes[0, 2].legend()

# Prediction Probability Distribution
axes[1, 0].hist(y_test_proba[y_test == 0], bins=30, alpha=0.7, label='No Diabetes')
axes[1, 0].hist(y_test_proba[y_test == 1], bins=30, alpha=0.7, label='Diabetes')
axes[1, 0].set_title('Prediction Probability Distribution')
axes[1, 0].set_xlabel('Predicted Probability')
axes[1, 0].legend()

# Model Metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
values = [test_accuracy, test_precision, test_recall, test_f1, test_roc_auc]
axes[1, 1].bar(metrics, values, color='skyblue')
axes[1, 1].set_ylim(0, 1)
axes[1, 1].set_title('Model Performance Metrics')
for i, v in enumerate(values):
    axes[1, 1].text(i, v + 0.02, f'{v:.2f}', ha='center')

# Train vs Test Accuracy
axes[1, 2].bar(['Train', 'Test'], [train_accuracy, test_accuracy], color=['green', 'blue'])
axes[1, 2].set_ylim(0, 1)
axes[1, 2].set_title('Training vs Testing Accuracy')
for i, v in enumerate([train_accuracy, test_accuracy]):
    axes[1, 2].text(i, v + 0.02, f'{v:.2f}', ha='center')

plt.show()

# =============================================================
# 8. GLUCOSE MEAN BAR CHART (YOUR REQUEST)
# =============================================================
mean_glucose = df.groupby("Outcome")["Glucose"].mean()
print("\nMean Glucose Level by Outcome:")
print(mean_glucose)

plt.figure(figsize=(6, 4))
bars = plt.bar(mean_glucose.index.astype(str), mean_glucose.values,
               color=["skyblue", "salmon"], edgecolor="black")
plt.title("Mean Glucose Level by Diabetes Outcome")
plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
plt.ylabel("Mean Glucose Level")
plt.grid(axis="y", linestyle="--", alpha=0.7)

# Add labels above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 1,
             f"{height:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.show()

# =============================================================
# 9. PREDICTION FUNCTION
# =============================================================
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness,
                     insulin, bmi, diabetes_pedigree, age):
    """
    Predict diabetes based on input values.
    Example:
    predict_diabetes(6, 148, 72, 35, 0, 33.6, 0.627, 50)
    """
    input_values = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree,
        'Age': age
    }

    input_array = np.array([[input_values[col] for col in feature_cols]])
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    print("\n" + "=" * 70)
    print("PREDICTION RESULT")
    print("=" * 70)
    for col in feature_cols:
        print(f"{col}: {input_values[col]}")
    print(f"\nPrediction: {'DIABETES ⚠️' if prediction == 1 else 'NO DIABETES ✓'}")
    print(f"Probability of Diabetes: {probability[1]:.1%}")
    print(f"Probability of No Diabetes: {probability[0]:.1%}")
    print("=" * 70)

    return prediction, probability

# Example prediction
print("\nEXAMPLE PREDICTION:")
predict_diabetes(0, 77.4, 89, 40, 105, 31.9, 1, 21)
