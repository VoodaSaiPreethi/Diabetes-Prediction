import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,roc_auc_score,precision_score,recall_score,f1_score
print("="*60)
print("LOADING MODELS")
print("="*60)
lr=joblib.load("logistic_regression.pkl")
rf=joblib.load("rf_model.pkl")
xgb=joblib.load("diabetes_xgboost_model.pkl")
print("✅ Logistic Regression Loaded")
print("✅ Random Forest Loaded")
print("✅ XGBoost Loaded")
df_scaled=pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\test_data.csv")
df_unscaled=pd.read_csv(r"C:\EVERYTHING\AIE\2nd year\4th Sem\ML\Lab Evaluation\Hackathon (Lab Evaluation 2)\dataset\dataset\test_data_imputed.csv")
X_scaled=df_scaled.drop('Outcome',axis=1)
y=df_scaled['Outcome']
X_unscaled=df_unscaled.drop('Outcome',axis=1)
print(f"\n✅ Test data loaded ({len(X_scaled)} samples)")
models={
    "Logistic Regression":(lr,X_scaled),
    "Random Forest":(rf,X_unscaled),
    "XGBoost":(xgb,X_unscaled)
}
print("\n"+"="*60)
print("MODEL COMPARISON")
print("="*60)
results=[]
best_rec=-1
best_auc=-1
best_name=None
best_model=None
for name,(model,X) in models.items():
    y_pred=model.predict(X)
    y_prob=model.predict_proba(X)[:,1]
    acc=accuracy_score(y,y_pred)
    auc=roc_auc_score(y,y_prob)
    prec=precision_score(y,y_pred)
    rec=recall_score(y,y_pred)
    f1=f1_score(y,y_pred)
    results.append([name,acc,auc,prec,rec,f1])
    print(f"\n{name}")
    print(f"Accuracy : {acc:.4f}")
    print(f"AUC      : {auc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
#selecting the logistic
    if rec>best_rec:
        best_rec=rec
        best_auc=auc
        best_name=name
        best_model=model
    elif abs(rec-best_rec)<0.01 and auc>best_auc:
        best_rec=rec
        best_auc=auc
        best_name=name
        best_model=model
print("\n"+"="*60)
print("SUMMARY")
print("="*60)
df_res=pd.DataFrame(results,columns=["Model","Accuracy","AUC","Precision","Recall","F1"])
print(df_res)
print("\n"+"="*60)
print("BEST MODEL")
print("="*60)
print(f"{best_name}")
print(f"Recall = {best_rec:.4f}")
print(f"AUC    = {best_auc:.4f}")
joblib.dump(best_model,"best_model.pkl")
print("Saved as best_model.pkl")