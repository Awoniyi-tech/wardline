"""
=============================================================================
  XGBoost Hyperparameter Tuning
  Method : RandomizedSearchCV (Phase 1) → GridSearchCV (Phase 2)
  Author : Aliyu Fathiu Kehinde
=============================================================================
"""

import os, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    RandomizedSearchCV, GridSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from xgboost import XGBClassifier
import sys

# A dual logger to write output to both console and a log file
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

SEED       = 42
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_DIR    = os.path.join(BASE_DIR, 'data', 'raw', 'CSV_Files')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results', 'xgb_tuning')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Redirect stdout to save a copy of terminal output to results/xgb_tuning/tuning_output.txt
sys.stdout = DualLogger(os.path.join(OUTPUT_DIR, 'tuning_output.txt'))

np.random.seed(SEED)

LABEL_ORDER  = ['Normal','PV Array Fault','Inverter Fault','Grid Anomaly','Sensor Fault']
FEATURES_RAW = ['Ipv','Vpv','Vdc','ia','ib','ic','va','vb','vc']
FEATURES     = FEATURES_RAW + ['PV_Power','I_imbalance','V_imbalance']

PALETTE = {
    'Normal':'#2196F3','PV Array Fault':'#FF9800',
    'Inverter Fault':'#F44336','Grid Anomaly':'#9C27B0','Sensor Fault':'#4CAF50'
}

# ─── FILE MAP ────────────────────────────────────────────────────────────────
FILE_MAP = {
    'F0L':'Normal',         'F0M':'Normal',
    'F1L':'PV Array Fault', 'F1M':'PV Array Fault',
    'F2L':'Inverter Fault', 'F2M':'Inverter Fault',
    'F3L':'Grid Anomaly',   'F3M':'Grid Anomaly',
    'F4L':'Sensor Fault',   'F4M':'Sensor Fault',
}

# =============================================================================
# 1. LOAD & PREPARE DATA
# =============================================================================
print("="*60)
print("STEP 1: Loading data ...")
print("="*60)
dfs = []
for fname, label in FILE_MAP.items():
    path = os.path.join(CSV_DIR, f'{fname}.csv')
    df = pd.read_csv(path, usecols=FEATURES_RAW).sample(5000, random_state=SEED)
    df['Fault_Class'] = label
    dfs.append(df)
data = pd.concat(dfs, ignore_index=True)

data['PV_Power']    = data['Ipv'] * data['Vpv']
data['I_imbalance'] = data[['ia','ib','ic']].std(axis=1)
data['V_imbalance'] = data[['va','vb','vc']].std(axis=1)

le = LabelEncoder()
le.fit(LABEL_ORDER)
data['label'] = le.transform(data['Fault_Class'])
CLASS_NAMES   = list(le.classes_)

X = data[FEATURES].values
y = data['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
print(f"  Train: {X_train_s.shape}  |  Test: {X_test_s.shape}\n")

# =============================================================================
# 2. BASELINE XGBoost (before tuning)
# =============================================================================
print("="*60)
print("STEP 2: Baseline XGBoost (default params) ...")
print("="*60)
xgb_base = XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    use_label_encoder=False, eval_metric='mlogloss',
    random_state=SEED, n_jobs=-1
)
xgb_base.fit(X_train_s, y_train)
y_pred_base = xgb_base.predict(X_test_s)

base_acc = accuracy_score(y_test, y_pred_base)
base_f1  = f1_score(y_test, y_pred_base, average='weighted')
cv_base  = cross_val_score(xgb_base, X_train_s, y_train,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            scoring='accuracy')
print(f"  Accuracy : {base_acc:.4f}")
print(f"  F1-Score : {base_f1:.4f}")
print(f"  CV Mean  : {cv_base.mean():.4f} ± {cv_base.std():.4f}\n")

# =============================================================================
# 3. PHASE 1 — RANDOMIZED SEARCH (broad exploration)
# =============================================================================
print("="*60)
print("STEP 3: Phase 1 — RandomizedSearchCV (25 iterations) ...")
print("="*60)

param_dist = {
    'n_estimators'      : [100, 200, 300, 400, 500],
    'max_depth'         : [3, 4, 5, 6, 7, 8, 10],
    'learning_rate'     : [0.01, 0.05, 0.1, 0.15, 0.2, 0.3],
    'subsample'         : [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree'  : [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'min_child_weight'  : [1, 3, 5, 7, 10],
    'gamma'             : [0, 0.1, 0.2, 0.3, 0.5, 1.0],
    'reg_alpha'         : [0, 0.01, 0.1, 0.5, 1.0],
    'reg_lambda'        : [0.5, 1.0, 1.5, 2.0, 5.0],
}

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

xgb_random = XGBClassifier(
    use_label_encoder=False, eval_metric='mlogloss',
    random_state=SEED, n_jobs=1
)

random_search = RandomizedSearchCV(
    estimator   = xgb_random,
    param_distributions = param_dist,
    n_iter      = 25,
    cv          = cv_strat,
    scoring     = 'f1_weighted',
    n_jobs      = -1,
    verbose     = 1,
    random_state= SEED,
    return_train_score = True
)

random_search.fit(X_train_s, y_train)

print(f"\n  Best CV F1 (Phase 1): {random_search.best_score_:.4f}")
print(f"  Best params (Phase 1):\n")
for k, v in random_search.best_params_.items():
    print(f"    {k:<22} = {v}")

best_p1 = random_search.best_params_

# =============================================================================
# 4. PHASE 2 — GRID SEARCH (fine-tune around best params)
# =============================================================================
print("\n" + "="*60)
print("STEP 4: Phase 2 — GridSearchCV (fine-tune) ...")
print("="*60)

def neighborhood(val, step, n=2, mn=None, mx=None):
    """Generate n values above and below val with given step."""
    candidates = sorted(set([round(val + i*step, 6) for i in range(-n, n+1)]))
    if mn is not None: candidates = [c for c in candidates if c >= mn]
    if mx is not None: candidates = [c for c in candidates if c <= mx]
    return candidates if candidates else [val]

param_grid = {
    'n_estimators'    : neighborhood(best_p1['n_estimators'],    50,  n=1, mn=50),
    'max_depth'       : neighborhood(best_p1['max_depth'],        1,   n=1, mn=2, mx=12),
    'learning_rate'   : neighborhood(best_p1['learning_rate'],    0.02,n=1, mn=0.01, mx=0.5),
    'subsample'       : [best_p1['subsample']],
    'colsample_bytree': [best_p1['colsample_bytree']],
    'min_child_weight': [best_p1['min_child_weight']],
    'gamma'           : [best_p1['gamma']],
    'reg_alpha'       : [best_p1['reg_alpha']],
    'reg_lambda'      : [best_p1['reg_lambda']],
}

# Show grid size
import math
grid_size = math.prod(len(v) for v in param_grid.values())
print(f"  Grid size: {grid_size} combinations × 5 folds = {grid_size*5} fits")

xgb_grid = XGBClassifier(
    use_label_encoder=False, eval_metric='mlogloss',
    random_state=SEED, n_jobs=1
)

grid_search = GridSearchCV(
    estimator  = xgb_grid,
    param_grid = param_grid,
    cv         = cv_strat,
    scoring    = 'f1_weighted',
    n_jobs     = -1,
    verbose    = 1,
    return_train_score = True
)

grid_search.fit(X_train_s, y_train)

print(f"\n  Best CV F1 (Phase 2): {grid_search.best_score_:.4f}")
print(f"  Best params (Phase 2):\n")
for k, v in grid_search.best_params_.items():
    print(f"    {k:<22} = {v}")

best_params = grid_search.best_params_

# =============================================================================
# 5. FINAL TUNED MODEL — TRAIN & EVALUATE
# =============================================================================
print("\n" + "="*60)
print("STEP 5: Training final tuned XGBoost ...")
print("="*60)

xgb_tuned = XGBClassifier(
    **best_params,
    use_label_encoder=False,
    eval_metric='mlogloss',
    random_state=SEED,
    n_jobs=-1
)
xgb_tuned.fit(X_train_s, y_train)
y_pred_tuned = xgb_tuned.predict(X_test_s)

tuned_acc  = accuracy_score(y_test, y_pred_tuned)
tuned_prec = precision_score(y_test, y_pred_tuned, average='weighted')
tuned_rec  = recall_score(y_test, y_pred_tuned, average='weighted')
tuned_f1   = f1_score(y_test, y_pred_tuned, average='weighted')
cv_tuned   = cross_val_score(xgb_tuned, X_train_s, y_train,
                              cv=cv_strat, scoring='accuracy')

print(f"\n  Accuracy  : {tuned_acc:.4f}   (was {base_acc:.4f}  | Δ {tuned_acc-base_acc:+.4f})")
print(f"  Precision : {tuned_prec:.4f}")
print(f"  Recall    : {tuned_rec:.4f}")
print(f"  F1-Score  : {tuned_f1:.4f}   (was {base_f1:.4f}  | Δ {tuned_f1-base_f1:+.4f})")
print(f"  CV Mean   : {cv_tuned.mean():.4f} ± {cv_tuned.std():.4f}   (was {cv_base.mean():.4f})")

print("\n  Classification Report (Tuned XGBoost):")
print(classification_report(y_test, y_pred_tuned, target_names=CLASS_NAMES))

# =============================================================================
# FIGURES
# =============================================================================
def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {name}")

# ── FIG T1 — BEFORE vs AFTER COMPARISON BAR CHART ────────────────────────────
print("\nGenerating figures ...")
metrics_names = ['Accuracy','Precision','Recall','F1-Score']
base_vals  = [base_acc,
              precision_score(y_test, y_pred_base, average='weighted'),
              recall_score(y_test, y_pred_base, average='weighted'),
              base_f1]
tuned_vals = [tuned_acc, tuned_prec, tuned_rec, tuned_f1]

x = np.arange(len(metrics_names))
w = 0.35
fig, ax = plt.subplots(figsize=(11, 6))
b1 = ax.bar(x - w/2, base_vals,  w, label='Baseline XGBoost', color='#90CAF9', edgecolor='white', linewidth=1.2)
b2 = ax.bar(x + w/2, tuned_vals, w, label='Tuned XGBoost',    color='#1565C0', edgecolor='white', linewidth=1.2)

for bar, v in zip(b1, base_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
            f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#555')
for bar, v in zip(b2, tuned_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
            f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1565C0')

ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_ylim(0.75, 1.05)
ax.set_title('Figure T1: Baseline vs Tuned XGBoost — Performance Comparison',
             fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11, frameon=False)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig('figT1_baseline_vs_tuned.png')

# ── FIG T2 — CONFUSION MATRIX (TUNED) ────────────────────────────────────────
short_names = ['Normal','PV Fault','Inv. Fault','Grid Anom.','Sensor Flt']
cm      = confusion_matrix(y_test, y_pred_tuned)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
            xticklabels=short_names, yticklabels=short_names,
            ax=ax, vmin=0, vmax=1, linewidths=0.5, linecolor='white',
            annot_kws={'size': 11, 'fontweight': 'bold'})
ax.set_title('Figure T2: Normalised Confusion Matrix — Tuned XGBoost',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Predicted', fontsize=11)
ax.set_ylabel('Actual', fontsize=11)
ax.tick_params(axis='x', rotation=30, labelsize=9)
ax.tick_params(axis='y', rotation=0,  labelsize=9)
plt.tight_layout()
savefig('figT2_tuned_confusion_matrix.png')

# ── FIG T3 — ROC CURVES (TUNED) ──────────────────────────────────────────────
from sklearn.preprocessing import label_binarize
y_test_bin   = label_binarize(y_test, classes=range(5))
y_score_base = xgb_base.predict_proba(X_test_s)
y_score_tuned= xgb_tuned.predict_proba(X_test_s)
line_colors  = ['#2196F3','#FF9800','#F44336','#9C27B0','#4CAF50']

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, y_score, title_str in [
        (axes[0], y_score_base,  'Baseline XGBoost'),
        (axes[1], y_score_tuned, 'Tuned XGBoost')]:
    for i, (cls, col) in enumerate(zip(CLASS_NAMES, line_colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2.0, label=f'{cls}  AUC={roc_auc:.4f}')
    ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title_str, fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8.5, frameon=True)
    ax.grid(alpha=0.3, linestyle='--')
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Figure T3: ROC Curves — Baseline vs Tuned XGBoost',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
savefig('figT3_roc_comparison.png')

# ── FIG T4 — CV SCORE DISTRIBUTION ──────────────────────────────────────────
cv_base_all  = cross_val_score(xgb_base,  X_train_s, y_train,
                                cv=StratifiedKFold(10, shuffle=True, random_state=SEED),
                                scoring='accuracy')
cv_tuned_all = cross_val_score(xgb_tuned, X_train_s, y_train,
                                cv=StratifiedKFold(10, shuffle=True, random_state=SEED),
                                scoring='accuracy')
fig, ax = plt.subplots(figsize=(10, 5))
folds = np.arange(1, 11)
ax.plot(folds, cv_base_all,  'o--', color='#90CAF9', lw=2, markersize=8,
        label=f'Baseline  (mean={cv_base_all.mean():.4f})')
ax.plot(folds, cv_tuned_all, 's-',  color='#1565C0', lw=2, markersize=8,
        label=f'Tuned     (mean={cv_tuned_all.mean():.4f})')
ax.fill_between(folds, cv_base_all, cv_tuned_all,
                alpha=0.15, color='#1565C0')
ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_xticks(folds)
ax.set_ylim(0.80, 1.01)
ax.set_title('Figure T4: 10-Fold CV Accuracy — Baseline vs Tuned XGBoost',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, frameon=False)
ax.grid(alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig('figT4_cv_fold_comparison.png')

# ── FIG T5 — HYPERPARAMETER IMPORTANCE (from RandomizedSearch) ───────────────
cv_results = pd.DataFrame(random_search.cv_results_)
param_cols  = [c for c in cv_results.columns if c.startswith('param_')]
corr_vals   = {}
for col in param_cols:
    try:
        corr = cv_results[col].astype(float).corr(cv_results['mean_test_score'])
        if not np.isnan(corr):
            corr_vals[col.replace('param_', '')] = abs(corr)
    except:
        pass

corr_series = pd.Series(corr_vals).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(9, 5))
colors_bar = ['#1565C0' if v > 0.15 else '#64B5F6' for v in corr_series.values]
ax.barh(corr_series.index, corr_series.values,
        color=colors_bar, edgecolor='white', linewidth=1)
ax.set_xlabel('|Correlation with CV F1 Score|', fontsize=12)
ax.set_title('Figure T5: Hyperparameter Sensitivity\n(from RandomizedSearchCV results)',
             fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig('figT5_hyperparam_sensitivity.png')

# ── FIG T6 — PER-CLASS F1 BEFORE vs AFTER ────────────────────────────────────
f1_base_per  = f1_score(y_test, y_pred_base,  average=None, labels=range(5))
f1_tuned_per = f1_score(y_test, y_pred_tuned, average=None, labels=range(5))
x = np.arange(5)
w = 0.35
fig, ax = plt.subplots(figsize=(12, 5))
b1 = ax.bar(x - w/2, f1_base_per,  w, label='Baseline', color='#90CAF9', edgecolor='white')
b2 = ax.bar(x + w/2, f1_tuned_per, w, label='Tuned',    color='#1565C0', edgecolor='white')
for bar, v in zip(b1, f1_base_per):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
            f'{v:.3f}', ha='center', va='bottom', fontsize=9)
for bar, v in zip(b2, f1_tuned_per):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
            f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1565C0')
ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES, fontsize=10, rotation=15)
ax.set_ylabel('F1 Score', fontsize=12)
ax.set_ylim(0.75, 1.05)
ax.set_title('Figure T6: Per-Class F1 Score — Baseline vs Tuned XGBoost',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, frameon=False)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig('figT6_perclass_f1_comparison.png')

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "="*60)
print("TUNING SUMMARY")
print("="*60)
print(f"\n{'Metric':<12} {'Baseline':>10} {'Tuned':>10} {'Gain':>10}")
print("-"*45)
metrics_summary = {
    'Accuracy' : (base_acc,  tuned_acc),
    'F1-Score' : (base_f1,   tuned_f1),
    'CV Mean'  : (cv_base.mean(), cv_tuned.mean()),
}
for m, (bv, tv) in metrics_summary.items():
    print(f"  {m:<12} {bv:>10.4f} {tv:>10.4f} {tv-bv:>+10.4f}")

print(f"\nBest Parameters (Final):")
for k, v in best_params.items():
    print(f"  {k:<22} = {v}")

print(f"\nAll tuning figures saved to: {os.path.abspath(OUTPUT_DIR)}")
print("\nDONE")
