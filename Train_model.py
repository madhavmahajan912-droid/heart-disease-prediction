import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings("ignore")

# ─── 1. Load & Validate Dataset ─────────────────────────────────────────────
print("\n" + "="*55)
print("   ❤️  Heart Disease Model — Training Pipeline")
print("="*55)

CSV_PATH = "heart.csv"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"❌ '{CSV_PATH}' not found. "
        "Download it from: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset"
    )

df = pd.read_csv(CSV_PATH)
print(f"\n✅ Dataset loaded  →  {df.shape[0]} rows × {df.shape[1]} columns")

# ─── 2. Basic Data Checks ────────────────────────────────────────────────────
print("\n📋 Null values per column:")
nulls = df.isnull().sum()
print(nulls[nulls > 0] if nulls.any() else "   None found ✅")

# Drop duplicates
before = len(df)
df = df.drop_duplicates()
after = len(df)
if before != after:
    print(f"⚠️  Removed {before - after} duplicate rows.")

# Validate target column
if "target" not in df.columns:
    raise ValueError("❌ 'target' column not found in dataset.")

print(f"\n🎯 Target distribution:\n{df['target'].value_counts().to_string()}")

# ─── 3. Features & Target ────────────────────────────────────────────────────
EXPECTED_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

missing = [c for c in EXPECTED_COLS if c not in df.columns]
if missing:
    raise ValueError(f"❌ Missing expected columns: {missing}")

X = df[EXPECTED_COLS]
y = df["target"]

print(f"\n📊 Features used ({len(EXPECTED_COLS)}): {EXPECTED_COLS}")

# ─── 4. Train / Test Split ───────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # keeps class balance in both splits
)
print(f"\n🔀 Split → Train: {len(X_train)} | Test: {len(X_test)}")

# ─── 5. Feature Scaling ──────────────────────────────────────────────────────
# RandomForest doesn't need scaling, but saving scaler for future model swaps
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─── 6. Hyperparameter Tuning (fast grid) ────────────────────────────────────
print("\n🔧 Running hyperparameter search (this may take ~30s)...")

param_grid = {
    "n_estimators":      [100, 200],
    "max_depth":         [None, 10, 20],
    "min_samples_split": [2, 5],
    "max_features":      ["sqrt", "log2"],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight="balanced"),
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0,
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
print(f"✅ Best params found: {best_params}")

# ─── 7. Train Final Model ────────────────────────────────────────────────────
model = RandomForestClassifier(
    **best_params,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ─── 8. Evaluation ───────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_prob)
cv_scores = cross_val_score(model, X, y, cv=10, scoring="accuracy")

print("\n" + "─"*55)
print("📈 MODEL PERFORMANCE")
print("─"*55)
print(f"   Test Accuracy    :  {accuracy * 100:.2f}%")
print(f"   ROC-AUC Score    :  {roc_auc:.4f}")
print(f"   10-Fold CV Mean  :  {cv_scores.mean() * 100:.2f}%  (±{cv_scores.std() * 100:.2f}%)")
print("─"*55)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

print("🔲 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"   TN={cm[0,0]}  FP={cm[0,1]}")
print(f"   FN={cm[1,0]}  TP={cm[1,1]}")

# ─── 9. Feature Importances ──────────────────────────────────────────────────
importance_df = pd.DataFrame({
    "Feature":   EXPECTED_COLS,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n🏆 Top Feature Importances:")
for _, row in importance_df.iterrows():
    bar = "█" * int(row["Importance"] * 40)
    print(f"   {row['Feature']:12s}  {bar:40s}  {row['Importance']:.4f}")

# ─── 10. Save Artifacts ──────────────────────────────────────────────────────
pickle.dump(model,          open("model.pkl",   "wb"))
pickle.dump(scaler,         open("scaler.pkl",  "wb"))
pickle.dump(EXPECTED_COLS,  open("columns.pkl", "wb"))

print("\n✅ Saved:")
print("   • model.pkl    — trained RandomForest model")
print("   • scaler.pkl   — fitted StandardScaler")
print("   • columns.pkl  — feature column order")
print("\n🚀 Run your Streamlit app with:  streamlit run heart_disease_app.py")
print("="*55 + "\n")