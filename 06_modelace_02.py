import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


# 1) NAČTENÍ DAT

DATA_FILE = "data_obohacena.xlsx"  
TARGET_COL = "TARGET"

df = pd.read_excel(DATA_FILE)


# 2) VÝBĚR PROMĚNNÝCH

features_num = [
    "NUM_AGE",
    "AMT_NET_INCOME",
    "NUM_DAYS_CREDIT_HISTORY",
    "CNT_REJECTED",
    "NUM_LEVEN_EMAIL",
    "POCET_OBYVATEL"
]

features_cat = [
    "TEXT_BANK",
    "TEXT_GENDER",
    "VELIKOST_OBCE"
]

cols_needed = features_num + features_cat + [TARGET_COL]
df = df[cols_needed].copy()



# 3) ČIŠTĚNÍ DAT


for col in features_num + [TARGET_COL]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# odstraním řádky s chybějícími hodnotami v klíčových proměnných
df = df.dropna(subset=cols_needed)

# rozumný filtr věku - lidé nad 100 let jsou extrémní outliery, stejně jako lidé pod 18 let (nejsou cílovou skupinou)
df = df[(df["NUM_AGE"] >= 18) & (df["NUM_AGE"] <= 100)]



# 4) FEATURE ENGINEERING - vytvoření nových proměnných na základě stávajících
df["LOG_INCOME"] = np.log1p(df["AMT_NET_INCOME"])
df["INCOME_PER_AGE"] = df["AMT_NET_INCOME"] / (df["NUM_AGE"] + 1)
df["REJECTS_PER_HISTORY"] = df["CNT_REJECTED"] / (df["NUM_DAYS_CREDIT_HISTORY"] + 1)


# 5) DUMMY PROMĚNNÉ - převedu kategorické proměnné na dummy proměnné (one-hot encoding)

df = pd.get_dummies(df, columns=features_cat, drop_first=True)

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]


#
# 6) TRAIN / TEST SPLIT - rozdělení dat na trénovací a testovací sadu (70/30) 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 7) MODEL 1: LOGISTICKÁ REGRESE (se škálováním) 

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(
    max_iter=5000,
    class_weight="balanced"
)

log_model.fit(X_train_scaled, y_train)

y_pred_log = log_model.predict_proba(X_test_scaled)[:, 1]
auc_log = roc_auc_score(y_test, y_pred_log)

print("=" * 60)
print(f"Logistická regrese (scaled) - ROC AUC: {auc_log:.3f}")


# 8) MODEL 2: RANDOM FOREST (bez škálování)

rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_leaf=10,
    random_state=42,
    class_weight="balanced_subsample"
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict_proba(X_test)[:, 1]
auc_rf = roc_auc_score(y_test, y_pred_rf)

print(f"Random Forest              - ROC AUC: {auc_rf:.3f}")
print("=" * 60)


# 9) TOP FEATURE IMPORTANCE (Random Forest) 

feat_imp = pd.DataFrame({
    "feature": X.columns,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTOP 15 nejdůležitějších proměnných (Random Forest):")
print(feat_imp.head(15).to_string(index=False))

# Výpis koeficientů pro Logistickou regresi
log_feat_imp = pd.DataFrame({
    "feature": X.columns,
    "coef": log_model.coef_[0]
}).sort_values("coef", ascending=False)

print("\nVLIV PROMĚNNÝCH (Logistická regrese):")
print(log_feat_imp.to_string(index=False))