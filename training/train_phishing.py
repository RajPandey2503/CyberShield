import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  CyberShield — Phishing Model Training")
print("=" * 60)

# ── 1. Load dataset ───────────────────────────────────────────
df = pd.read_csv('training/dataset_phishing.csv')
print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"   Target distribution:\n{df['status'].value_counts()}")

# ── 2. Feature selection (15 best features) ──────────────────
FEATURES = [
    'length_url', 'ip', 'https_token', 'nb_subdomains',
    'nb_at', 'phish_hints', 'shortening_service', 'nb_slash',
    'punycode', 'domain_in_title', 'nb_dots', 'prefix_suffix',
    'suspecious_tld', 'statistical_report', 'page_rank'
]

df['status'] = df['status'].map({'legitimate': 0, 'phishing': 1})
df_clean = df[FEATURES + ['status']].dropna().copy()

# Normalize non-binary features to [0, 1]
for col in FEATURES:
    if df_clean[col].max() > 1:
        col_min = df_clean[col].min()
        col_max = df_clean[col].max()
        df_clean[col] = (df_clean[col] - col_min) / (col_max - col_min + 1e-7)

X = df_clean[FEATURES].values
y = df_clean['status'].values

print(f"\n✅ Features prepared: {X.shape}")
print(f"   Legitimate: {(y==0).sum()} | Phishing: {(y==1).sum()}")

# ── 3. Train/test split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train: {len(X_train)} | Test: {len(X_test)}")

# ── 4. Build ensemble (RF + XGBoost + soft voting) ───────────
print("\n⏳ Training ensemble model (RF + XGBoost)...")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

ensemble = VotingClassifier(
    estimators=[('rf', rf), ('xgb', xgb_model)],
    voting='soft',
    weights=[1, 1]
)

ensemble.fit(X_train, y_train)
print("✅ Training complete!")

# ── 5. Evaluate ───────────────────────────────────────────────
y_pred = ensemble.predict(X_test)
y_prob = ensemble.predict_proba(X_test)[:, 1]

print("\n" + "=" * 60)
print("  EVALUATION RESULTS")
print("=" * 60)
print(classification_report(y_test, y_pred,
      target_names=['Legitimate', 'Phishing']))

auc = roc_auc_score(y_test, y_prob)
print(f"  AUC-ROC Score : {auc:.4f}")

# Cross-validation
cv_scores = cross_val_score(ensemble, X, y, cv=5, scoring='accuracy')
print(f"  5-Fold CV Acc : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("=" * 60)

# ── 6. Feature importances from RF ───────────────────────────
rf_trained = ensemble.estimators_[0]
importances = rf_trained.feature_importances_
print("\nFeature Importances (RF):")
for name, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
    bar = '█' * int(imp * 50)
    print(f"  {name:<25} {imp:.4f}  {bar}")

# ── 7. Save plots ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('CyberShield — Phishing Model Evaluation', fontsize=14, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legitimate', 'Phishing'])
disp.plot(ax=axes[0], cmap='Blues', colorbar=False)
axes[0].set_title('Confusion Matrix')

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Feature importance bar chart
sorted_idx = np.argsort(importances)[-10:]
axes[2].barh([FEATURES[i] for i in sorted_idx],
             importances[sorted_idx], color='steelblue')
axes[2].set_title('Top 10 Feature Importances')
axes[2].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('training/phishing_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Evaluation plots saved: training/phishing_evaluation.png")

# ── 8. Save model ─────────────────────────────────────────────
model_data = {
    'model': ensemble,
    'features': FEATURES,
    'threshold': 0.5
}
joblib.dump(model_data, 'models/phishing_model.pkl')
print("✅ Model saved: models/phishing_model.pkl")
print("\n🎉 Phase 2 complete! Model ready.")