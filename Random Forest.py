import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, precision_score, recall_score
)

#loading data
train_df = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\train_data_imputed.csv")
test_df  = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\test_data_imputed.csv")
print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)
print("\nTrain class distribution:\n", train_df["Outcome"].value_counts())
print("\nTest class distribution:\n",  test_df["Outcome"].value_counts())

#splitting features and target
X_train = train_df.drop("Outcome", axis=1)
y_train = train_df["Outcome"]
X_test  = test_df.drop("Outcome", axis=1)
y_test  = test_df["Outcome"]

#training random forest
rf_model = RandomForestClassifier(
    n_estimators=300,          
    max_depth=5,               
    min_samples_split=15,      
    min_samples_leaf=5,        
    max_features='sqrt',
    class_weight='balanced',
    random_state=42
)
rf_model.fit(X_train, y_train)
print("\nRandom Forest trained successfully.")
joblib.dump(rf_model,"rf_model.pkl")
print("Model saved as rf_model.pkl")

#prediction part
#doing it on training data
y_train_pred      = rf_model.predict(X_train)
y_train_pred_prob = rf_model.predict_proba(X_train)[:, 1]

#doing it on testing data
y_test_pred       = rf_model.predict(X_test)
y_test_pred_prob  = rf_model.predict_proba(X_test)[:, 1]

#the metrics for the evaluation of the model
def print_metrics(y_true, y_pred, y_prob, label=""):
    print(f"\n{'='*45}")
    print(f" Results on {label} Data")
    print(f"{'='*45}")
    print(f" Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f" AUC-ROC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(f" Precision: {precision_score(y_true, y_pred):.4f}")
    print(f" Recall   : {recall_score(y_true, y_pred):.4f}")
    print(f" F1-Score : {f1_score(y_true, y_pred):.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=["No Diabetes", "Diabetes"]))
print_metrics(y_train, y_train_pred, y_train_pred_prob, label="TRAIN")
print_metrics(y_test,  y_test_pred,  y_test_pred_prob,  label="TEST")

#the plots to show the results
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Random Forest — Diabetes Risk Prediction", fontsize=16, fontweight="bold", y=1.01)

#confusion matrix for the training data
cm_train = confusion_matrix(y_train, y_train_pred)
sns.heatmap(cm_train, annot=True, fmt="d", cmap="Blues", ax=axes[0][0],
            xticklabels=["No Diabetes","Diabetes"], yticklabels=["No Diabetes","Diabetes"])
axes[0][0].set_title("Confusion Matrix — Train")
axes[0][0].set_xlabel("Predicted")
axes[0][0].set_ylabel("Actual")

#confusion matrix for the testing data
cm_test = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm_test, annot=True, fmt="d", cmap="Oranges", ax=axes[0][1],
            xticklabels=["No Diabetes","Diabetes"], yticklabels=["No Diabetes","Diabetes"])
axes[0][1].set_title("Confusion Matrix — Test")
axes[0][1].set_xlabel("Predicted")
axes[0][1].set_ylabel("Actual")

#roc curves for the testing and training data
fpr_tr, tpr_tr, _ = roc_curve(y_train, y_train_pred_prob)
fpr_te, tpr_te, _ = roc_curve(y_test,  y_test_pred_prob)
auc_tr = roc_auc_score(y_train, y_train_pred_prob)
auc_te = roc_auc_score(y_test,  y_test_pred_prob)
axes[0][2].plot(fpr_tr, tpr_tr, label=f"Train AUC = {auc_tr:.3f}", color="steelblue", lw=2)
axes[0][2].plot(fpr_te, tpr_te, label=f"Test  AUC = {auc_te:.3f}", color="darkorange", lw=2)
axes[0][2].plot([0,1],[0,1], "k--", lw=1)
axes[0][2].set_title("ROC Curve — Train vs Test")
axes[0][2].set_xlabel("False Positive Rate")
axes[0][2].set_ylabel("True Positive Rate")
axes[0][2].legend()
axes[0][2].grid(alpha=0.3)
importances = rf_model.feature_importances_
feature_names = X_train.columns.tolist()
feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
feat_df = feat_df.sort_values("Importance", ascending=True)
axes[1][0].barh(feat_df["Feature"], feat_df["Importance"], color="steelblue")
axes[1][0].set_title("Feature Importance")
axes[1][0].set_xlabel("Importance Score")
axes[1][0].grid(axis="x", alpha=0.3)
axes[1][1].hist(y_test_pred_prob[y_test == 0], bins=20, alpha=0.6, color="steelblue",  label="No Diabetes")
axes[1][1].hist(y_test_pred_prob[y_test == 1], bins=20, alpha=0.6, color="darkorange", label="Diabetes")
axes[1][1].axvline(0.5, color="red", linestyle="--", lw=1.5, label="Threshold = 0.5")
axes[1][1].set_title("Prediction Probability Distribution — Test")
axes[1][1].set_xlabel("Predicted Probability")
axes[1][1].set_ylabel("Count")
axes[1][1].legend()
axes[1][1].grid(alpha=0.3)
#bar chart for metrics comparison
metrics_labels = ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1-Score"]
train_scores = [
    accuracy_score(y_train, y_train_pred),
    roc_auc_score(y_train, y_train_pred_prob),
    precision_score(y_train, y_train_pred),
    recall_score(y_train, y_train_pred),
    f1_score(y_train, y_train_pred)
]
test_scores = [
    accuracy_score(y_test, y_test_pred),
    roc_auc_score(y_test, y_test_pred_prob),
    precision_score(y_test, y_test_pred),
    recall_score(y_test, y_test_pred),
    f1_score(y_test, y_test_pred)
]
x = np.arange(len(metrics_labels))
width = 0.35
axes[1][2].bar(x - width/2, train_scores, width, label="Train", color="steelblue",  alpha=0.85)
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
plt.savefig("random_forest_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as: random_forest_results.png")
