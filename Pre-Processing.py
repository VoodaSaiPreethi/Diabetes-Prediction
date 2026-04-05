# 1. Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


# 2. Load Dataset
df = pd.read_csv(r"C:\Users\preet\OneDrive\Desktop\datasetmhackathon\diabetes.csv")

print("Original Data:")
print(df.head())


# 3. Handle Hidden Missing Values (0 → NaN)
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[zero_cols] = df[zero_cols].replace(0, np.nan)


# 4. Split Features & Target
X = df.drop('Outcome', axis=1)
y = df['Outcome']


# 5. Train-Test Split (FIRST 🔥)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 6. Imputation (fit ONLY on train)
imputer = SimpleImputer(strategy='median')

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)


# 7. Scaling (fit ONLY on train)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)


# Convert to DataFrames
X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)

y_train_df = pd.DataFrame(y_train.reset_index(drop=True), columns=['Outcome'])
y_test_df = pd.DataFrame(y_test.reset_index(drop=True), columns=['Outcome'])


# =========================
# 💾 SAVE TRAIN & TEST DATA
# =========================
train_df = pd.concat([X_train_df, y_train_df], axis=1)
test_df = pd.concat([X_test_df, y_test_df], axis=1)

train_df.to_csv("train_data.csv", index=False)
test_df.to_csv("test_data.csv", index=False)


# =========================
# 💾 SAVE FULL PROCESSED DATASET (OPTIONAL)
# =========================

# Apply same preprocessing to FULL dataset (for reference only)
X_full_imputed = imputer.transform(X)
X_full_scaled = scaler.transform(X_full_imputed)

processed_df = pd.DataFrame(X_full_scaled, columns=X.columns)
processed_df['Outcome'] = y

processed_df.to_csv("processed_diabetes.csv", index=False)


print("\n✅ Done (No Data Leakage Version)")
print("Saved files:")
print("1. train_data.csv")
print("2. test_data.csv")
print("3. processed_diabetes.csv")