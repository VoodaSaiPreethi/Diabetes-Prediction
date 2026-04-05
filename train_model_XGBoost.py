import pandas as pd
import joblib
import json
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve
#load data
train_df = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\train_data_imputed.csv")
test_df  = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\test_data_imputed.csv")
train_full = train_df.copy()
test_full  = test_df.copy()
before = len(test_full)
test_full = test_full.merge(
    train_full.drop_duplicates(),
    how='left',
    indicator=True
)
test_full = test_full[test_full['_merge'] == 'left_only'].drop('_merge', axis=1)
after = len(test_full)
print(f"\nRemoved {before - after} duplicate rows from test set")
train = train_full
test  = test_full
TARGET = "Outcome"
X_train = train.drop(TARGET, axis=1)
y_train = train[TARGET]
X_test = test.drop(TARGET, axis=1)
y_test = test[TARGET]
print("Train:", X_train.shape)
print("Test :", X_test.shape)
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos
model = XGBClassifier(
    n_estimators=100,
    max_depth=2,              # ↓ VERY IMPORTANT
    learning_rate=0.03,       # ↓ slower learning
    subsample=0.6,
    colsample_bytree=0.6,
    reg_alpha=2,              # ↑ L1 regularization
    reg_lambda=2,             # ↑ L2 regularization
    gamma=1,                  # ↑ split penalty
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42
)
#training
model.fit(X_train, y_train)
y_train_pred = model.predict(X_train)
y_train_proba = model.predict_proba(X_train)[:,1]
print("\nTRAIN RESULTS")
print("Accuracy :", accuracy_score(y_train, y_train_pred))
print("AUC      :", roc_auc_score(y_train, y_train_proba))
print("F1       :", f1_score(y_train, y_train_pred))
print("Recall   :", recall_score(y_train, y_train_pred))
print("Precision:", precision_score(y_train, y_train_pred))
#performing cross validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\nCROSS VALIDATION")
print("AUC:", cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc').mean())
print("Accuracy:", cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy').mean())
print("F1:", cross_val_score(model, X_train, y_train, cv=cv, scoring='f1').mean())
print("Recall:", cross_val_score(model, X_train, y_train, cv=cv, scoring='recall').mean())
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]
print("\nTEST RESULTS")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("AUC      :", roc_auc_score(y_test, y_proba))
print("F1       :", f1_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
sns.set_style("whitegrid")
y_train_pred = model.predict(X_train)
y_train_proba = model.predict_proba(X_train)[:, 1]
#confusion matrix
cm_train = confusion_matrix(y_train, y_train_pred)
cm_test = confusion_matrix(y_test, y_pred)
#roc
fpr_tr, tpr_tr, _ = roc_curve(y_train, y_train_proba)
fpr_te, tpr_te, _ = roc_curve(y_test, y_proba)
auc_tr = roc_auc_score(y_train, y_train_proba)
auc_te = roc_auc_score(y_test, y_proba)
#figure
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("XGBoost — Diabetes Risk Prediction", fontsize=16, fontweight="bold", y=1.01)
#confusion marix for train
sns.heatmap(cm_train, annot=True, fmt="d", cmap="Blues", ax=axes[0][0],
            xticklabels=["No Diabetes","Diabetes"], yticklabels=["No Diabetes","Diabetes"])
axes[0][0].set_title("Confusion Matrix — Train")
axes[0][0].set_xlabel("Predicted")
axes[0][0].set_ylabel("Actual")
#confusion matrix fro test
sns.heatmap(cm_test, annot=True, fmt="d", cmap="Oranges", ax=axes[0][1],
            xticklabels=["No Diabetes","Diabetes"], yticklabels=["No Diabetes","Diabetes"])
axes[0][1].set_title("Confusion Matrix — Test")
axes[0][1].set_xlabel("Predicted")
axes[0][1].set_ylabel("Actual")

#roc curves
axes[0][2].plot(fpr_tr, tpr_tr, label=f"Train AUC = {auc_tr:.3f}", color="steelblue", lw=2)
axes[0][2].plot(fpr_te, tpr_te, label=f"Test  AUC = {auc_te:.3f}", color="darkorange", lw=2)
axes[0][2].plot([0,1],[0,1], "k--", lw=1)
axes[0][2].set_title("ROC Curve — Train vs Test")
axes[0][2].set_xlabel("False Positive Rate")
axes[0][2].set_ylabel("True Positive Rate")
axes[0][2].legend()
axes[0][2].grid(alpha=0.3)
importances = model.feature_importances_
feature_names = X_train.columns.tolist()
feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
feat_df = feat_df.sort_values("Importance", ascending=True)
axes[1][0].barh(feat_df["Feature"], feat_df["Importance"], color="steelblue")
axes[1][0].set_title("Feature Importance")
axes[1][0].set_xlabel("Importance Score")
axes[1][0].grid(axis="x", alpha=0.3)
axes[1][1].hist(y_proba[y_test == 0], bins=20, alpha=0.6, color="steelblue", label="No Diabetes")
axes[1][1].hist(y_proba[y_test == 1], bins=20, alpha=0.6, color="darkorange", label="Diabetes")
axes[1][1].axvline(0.5, color="red", linestyle="--", lw=1.5, label="Threshold = 0.5")
axes[1][1].set_title("Prediction Probability Distribution — Test")
axes[1][1].set_xlabel("Predicted Probability")
axes[1][1].set_ylabel("Count")
axes[1][1].legend()
axes[1][1].grid(alpha=0.3)
metrics_labels = ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1-Score"]
train_scores = [
    accuracy_score(y_train, y_train_pred),
    roc_auc_score(y_train, y_train_proba),
    precision_score(y_train, y_train_pred),
    recall_score(y_train, y_train_pred),
    f1_score(y_train, y_train_pred)
]
test_scores = [
    accuracy_score(y_test, y_pred),
    roc_auc_score(y_test, y_proba),
    precision_score(y_test, y_pred),
    recall_score(y_test, y_pred),
    f1_score(y_test, y_pred)
]
x = np.arange(len(metrics_labels))
width = 0.35
axes[1][2].bar(x - width/2, train_scores, width, label="Train", color="steelblue", alpha=0.85)
axes[1][2].bar(x + width/2, test_scores,  width, label="Test",  color="darkorange", alpha=0.85)
axes[1][2].set_xticks(x)
axes[1][2].set_xticklabels(metrics_labels, rotation=15)
axes[1][2].set_ylim(0, 1.1)
axes[1][2].set_title("Metrics Comparison — Train vs Test")
axes[1][2].set_ylabel("Score")
axes[1][2].legend()
axes[1][2].grid(axis="y", alpha=0.3)
for i, (tr, te) in enumerate(zip(train_scores, test_scores)):
    axes[1][2].text(i - width/2, tr + 0.02, f"{tr:.2f}", ha="center", fontsize=8)
    axes[1][2].text(i + width/2, te + 0.02, f"{te:.2f}", ha="center", fontsize=8)

plt.tight_layout()
plt.show()
joblib.dump(model, "diabetes_xgboost_model.pkl")
FEATURE_INSIGHTS = {
    "Glucose": {
        "reason": "High glucose indicates poor sugar control.",
        "precaution": ["Reduce sugar", "Exercise daily", "Monitor glucose"]
    },
    "BMI": {
        "reason": "High BMI increases diabetes risk.",
        "precaution": ["Maintain healthy weight", "Balanced diet"]
    },
    "Age": {
        "reason": "Risk increases with age.",
        "precaution": ["Regular checkups", "Stay active"]
    }
}
with open("feature_insights.json", "w") as f:
    json.dump(FEATURE_INSIGHTS, f)
print("\nModel + insights saved")