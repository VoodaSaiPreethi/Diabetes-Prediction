import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    roc_curve, precision_score, recall_score, f1_score
)
import joblib
#loading data
train_df = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\train_data.csv")
test_df  = pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\test_data.csv")
X_train = train_df.drop('Outcome', axis=1)
y_train = train_df['Outcome']
X_test = test_df.drop('Outcome', axis=1)
y_test = test_df['Outcome']

#training model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "logistic_regression.pkl")

#the predictions
y_pred_test  = model.predict(X_test)
y_pred_train = model.predict(X_train)
y_prob_test  = model.predict_proba(X_test)[:, 1]
y_prob_train = model.predict_proba(X_train)[:, 1]

#the metrics for model evaluation
metrics = {
    "Accuracy"  : [accuracy_score(y_train, y_pred_train),  accuracy_score(y_test, y_pred_test)],
    "AUC-ROC"   : [roc_auc_score(y_train, y_prob_train),   roc_auc_score(y_test, y_prob_test)],
    "Precision" : [precision_score(y_train, y_pred_train), precision_score(y_test, y_pred_test)],
    "Recall"    : [recall_score(y_train, y_pred_train),    recall_score(y_test, y_pred_test)],
    "F1 Score"  : [f1_score(y_train, y_pred_train),        f1_score(y_test, y_pred_test)],
}
from sklearn.metrics import classification_report
print("LOGISTIC REGRESSION RESULTS")
print(f"\nTrain Accuracy : {metrics['Accuracy'][0]:.4f}")
print(f"Test Accuracy  : {metrics['Accuracy'][1]:.4f}")
print(f"AUC-ROC        : {metrics['AUC-ROC'][1]:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_test, target_names=["No Diabetes", "Diabetes"]))
print(f"\n{'Metric':<12} {'Train':>8} {'Test':>8}")
print("-" * 30)
for m, (tr, te) in metrics.items():
    print(f"{m:<12} {tr:>8.4f} {te:>8.4f}")
#figure
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Logistic Regression - Model Evaluation", fontsize=15, fontweight='bold')
cm = confusion_matrix(y_test, y_pred_test)
cm_display = cm.T 
labels = ["No Diabetes", "Diabetes"]
ax1 = axes[0]
im = ax1.imshow(cm_display, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax1)
ax1.set_xticks([0, 1])
ax1.set_yticks([0, 1])
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_xlabel("Actual Label", fontsize=11, fontweight='bold')
ax1.set_ylabel("Predicted Label", fontsize=11, fontweight='bold')
ax1.set_title("Confusion Matrix", fontsize=12)
thresh = cm_display.max() / 2
for i in range(2):
    for j in range(2):
        ax1.text(j, i, str(cm_display[i, j]),
                 ha='center', va='center', fontsize=14,
                 color='white' if cm_display[i, j] > thresh else 'black')
#roc curve plot for train and test
fpr_train, tpr_train, _ = roc_curve(y_train, y_prob_train)
fpr_test,  tpr_test,  _ = roc_curve(y_test,  y_prob_test)
auc_train = roc_auc_score(y_train, y_prob_train)
auc_test  = roc_auc_score(y_test,  y_prob_test)
ax2 = axes[1]
ax2.plot(fpr_train, tpr_train, color='steelblue', lw=2,
         label=f"Train AUC = {auc_train:.4f}")
ax2.plot(fpr_test,  tpr_test,  color='coral',     lw=2,
         label=f"Test  AUC = {auc_test:.4f}")
ax2.plot([0, 1], [0, 1], 'k--', lw=1, label="Random Classifier")
ax2.set_xlabel("False Positive Rate", fontsize=11)
ax2.set_ylabel("True Positive Rate", fontsize=11)
ax2.set_title("ROC Curve (Train vs Test)", fontsize=12)
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(alpha=0.3)
#bar chart of all metrics
ax3 = axes[2]
metric_names = list(metrics.keys())
train_vals   = [metrics[m][0] for m in metric_names]
test_vals    = [metrics[m][1] for m in metric_names]
x = np.arange(len(metric_names))
width = 0.35
bars1 = ax3.bar(x - width/2, train_vals, width, label='Train',
                color='steelblue', edgecolor='black')
bars2 = ax3.bar(x + width/2, test_vals,  width, label='Test',
                color='coral',     edgecolor='black')
ax3.set_ylim(0, 1.15)
ax3.set_xticks(x)
ax3.set_xticklabels(metric_names, fontsize=9)
ax3.set_ylabel("Score", fontsize=11)
ax3.set_title("Train vs Test - All Metrics", fontsize=12)
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.3)
for bar in bars1:
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.02,
             f"{bar.get_height():.2f}",
             ha='center', fontsize=8, fontweight='bold')
for bar in bars2:
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.02,
             f"{bar.get_height():.2f}",
             ha='center', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig("lr_full_evaluation.png", dpi=150)
plt.show()
print("\nupdated evaluation figure saved.")