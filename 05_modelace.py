import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

# načtení dat
df = pd.read_excel("data.xlsx")

# výběr proměnných
features = [
    "NUM_AGE",
    "AMT_NET_INCOME",
    "NUM_DAYS_CREDIT_HISTORY",
    "CNT_REJECTED",
    "NUM_LEVEN_EMAIL"
]

df = df[features + ["TARGET"]].dropna()

X = df[features]
y = df["TARGET"]

# rozdělení dat
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# predikce
y_pred_proba = model.predict_proba(X_test)[:,1]

# vyhodnocení
auc = roc_auc_score(y_test, y_pred_proba)
print("ROC AUC:", round(auc, 3))
