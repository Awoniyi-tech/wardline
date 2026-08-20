import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc
)
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'CSV_Files')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# ─── COLOUR PALETTE ────────────────────────────────────────────────────────────
PALETTE = {
    'Normal':         '#2196F3',
    'PV Array Fault': '#FF9800',
    'Inverter Fault': '#F44336',
    'Grid Anomaly':   '#9C27B0',
    'Sensor Fault':   '#4CAF50',
}
LABEL_ORDER = ['Normal','PV Array Fault','Inverter Fault','Grid Anomaly','Sensor Fault']

# ─── 1. DATA LOADING ───────────────────────────────────────────────────────────
print("Loading data ...")
FILE_MAP = {
    'F0L': 'Normal',         'F0M': 'Normal',
    'F1L': 'PV Array Fault', 'F1M': 'PV Array Fault',
    'F2L': 'Inverter Fault', 'F2M': 'Inverter Fault',
    'F3L': 'Grid Anomaly',   'F3M': 'Grid Anomaly',
    'F4L': 'Sensor Fault',   'F4M': 'Sensor Fault',
}
FEATURES_RAW = ['Ipv','Vpv','Vdc','ia','ib','ic','va','vb','vc']

dfs = []
for fname, label in FILE_MAP.items():
    df = pd.read_csv(os.path.join(CSV_DIR, f'{fname}.csv'),
                     usecols=FEATURES_RAW).sample(5000, random_state=SEED)
    df['Fault_Class'] = label
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
print(f"  Total rows: {len(data)}")

# ─── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
data['PV_Power']      = data['Ipv'] * data['Vpv']
data['I_imbalance']   = data[['ia','ib','ic']].std(axis=1)
data['V_imbalance']   = data[['va','vb','vc']].std(axis=1)

FEATURES = FEATURES_RAW + ['PV_Power','I_imbalance','V_imbalance']

# ─── 3. PREPROCESSING ──────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(LABEL_ORDER)
data['label'] = le.transform(data['Fault_Class'])

X = data[FEATURES].values
y = data['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─── 4. TRAIN CLASSIFIERS ──────────────────────────────────────────────────────
print("Training classifiers ...")
dt  = DecisionTreeClassifier(max_depth=8, random_state=SEED)
rf  = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                     use_label_encoder=False, eval_metric='mlogloss',
                     random_state=SEED, n_jobs=-1)

dt.fit(X_train_s, y_train)
rf.fit(X_train_s, y_train)
xgb.fit(X_train_s, y_train)

y_pred_dt  = dt.predict(X_test_s)
y_pred_rf  = rf.predict(X_test_s)
y_pred_xgb = xgb.predict(X_test_s)

# ─── 5. CROSS-VALIDATION ───────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_dt  = cross_val_score(dt,  X_train_s, y_train, cv=cv, scoring='accuracy')
cv_rf  = cross_val_score(rf,  X_train_s, y_train, cv=cv, scoring='accuracy')
cv_xgb = cross_val_score(xgb, X_train_s, y_train, cv=cv, scoring='accuracy')

results = {}
for name, y_pred, cv_scores in [
        ('Decision Tree', y_pred_dt, cv_dt),
        ('Random Forest', y_pred_rf, cv_rf),
        ('XGBoost',       y_pred_xgb, cv_xgb)]:
    results[name] = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall':    recall_score(y_test, y_pred, average='weighted'),
        'f1':        f1_score(y_test, y_pred, average='weighted'),
        'cv_mean':   cv_scores.mean(),
        'cv_std':    cv_scores.std(),
    }
    print(f"  {name}: acc={results[name]['accuracy']:.4f}  F1={results[name]['f1']:.4f}  "
          f"CV={results[name]['cv_mean']:.4f}±{results[name]['cv_std']:.4f}")

CLASS_NAMES = list(le.classes_)

# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 – CLASS DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 1 – Class Distribution ...")
counts = data['Fault_Class'].value_counts().reindex(LABEL_ORDER)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(LABEL_ORDER, counts.values,
              color=[PALETTE[c] for c in LABEL_ORDER],
              edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 150,
            f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_xlabel('Fault Class', fontsize=13)
ax.set_ylabel('Number of Samples', fontsize=13)
ax.set_title('Figure 4.1: Class Distribution Across the GPVS-Faults Dataset', fontsize=14, fontweight='bold', pad=15)
ax.set_ylim(0, counts.max() * 1.18)
ax.grid(axis='y', alpha=0.35, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_1_class_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_1_class_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 – FEATURE DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 2 – Feature Distributions ...")
feat_plot = ['Ipv','Vpv','Vdc','PV_Power','I_imbalance','V_imbalance']
feat_labels = {
    'Ipv': 'PV Current Ipv (A)',
    'Vpv': 'PV Voltage Vpv (V)',
    'Vdc': 'DC Bus Voltage Vdc (V)',
    'PV_Power': 'PV Power (W)',
    'I_imbalance': 'Current Imbalance (A)',
    'V_imbalance': 'Voltage Imbalance (V)',
}
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, feat in zip(axes.flat, feat_plot):
    for cls in LABEL_ORDER:
        subset = data[data['Fault_Class'] == cls][feat]
        ax.hist(subset, bins=60, alpha=0.55, label=cls,
                color=PALETTE[cls], density=True)
    ax.set_title(feat_labels[feat], fontsize=11, fontweight='bold')
    ax.set_xlabel('Value', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=0.25, linestyle='--')
handles = [mpatches.Patch(color=PALETTE[c], label=c) for c in LABEL_ORDER]
fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=10,
           bbox_to_anchor=(0.5, -0.04), frameon=False)
fig.suptitle('Figure 4.2: Feature Distributions by Fault Class', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_2_feature_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_2_feature_distributions.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 – CORRELATION HEATMAP (Normal class)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 3 – Correlation Heatmap ...")
normal_data = data[data['Fault_Class'] == 'Normal'][FEATURES]
corr = normal_data.corr()
fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, square=True,
            linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 8})
ax.set_title('Figure 4.3: Feature Correlation Matrix (Normal Operating Class)', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_3_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_3_correlation_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 – BOX PLOTS (PV Power & I_imbalance)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 4 – Box Plots ...")
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, feat, ylabel in zip(axes,
                              ['PV_Power', 'I_imbalance'],
                              ['PV Power (W)', 'Current Imbalance (A)']):
    bp = ax.boxplot([data[data['Fault_Class']==c][feat].values for c in LABEL_ORDER],
                    patch_artist=True, notch=False, widths=0.55,
                    medianprops=dict(color='black', linewidth=2))
    for patch, cls in zip(bp['boxes'], LABEL_ORDER):
        patch.set_facecolor(PALETTE[cls])
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([c.replace(' ', '\n') for c in LABEL_ORDER], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(ylabel, fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Figure 4.4: Box Plots of Key Discriminating Features by Fault Class',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_4_boxplots.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_4_boxplots.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 – CLASSIFIER PERFORMANCE COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 5 – Classifier Comparison ...")
metrics_plot = ['accuracy','precision','recall','f1']
metric_labels = ['Accuracy','Precision','Recall','F1-Score']
classifiers = ['Decision Tree','Random Forest','XGBoost']
x = np.arange(len(metrics_plot))
width = 0.25
colors = ['#5C85D6','#E07B39','#4DB870']
fig, ax = plt.subplots(figsize=(11, 6))
for i, (clf, col) in enumerate(zip(classifiers, colors)):
    vals = [results[clf][m] for m in metrics_plot]
    bars = ax.bar(x + i*width, vals, width, label=clf, color=col, edgecolor='white', linewidth=1)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_ylim(0, 1.12)
ax.set_title('Figure 4.5: Performance Comparison of Fault Detection Classifiers', fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11, frameon=False)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_5_classifier_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_5_classifier_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 – CONFUSION MATRICES (3 classifiers)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 6 – Confusion Matrices ...")
short_names = ['Normal','PV Fault','Inv. Fault','Grid Anom.','Sensor Flt']
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, y_pred) in zip(axes, [
        ('Decision Tree', y_pred_dt),
        ('Random Forest', y_pred_rf),
        ('XGBoost',       y_pred_xgb)]):
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=short_names, yticklabels=short_names,
                ax=ax, vmin=0, vmax=1, cbar=True,
                linewidths=0.5, linecolor='white',
                annot_kws={'size': 9})
    ax.set_title(name, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)
fig.suptitle('Figure 4.6: Normalised Confusion Matrices for All Three Classifiers',
             fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_6_confusion_matrices.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_6_confusion_matrices.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 7 – ROC CURVES (XGBoost, one-vs-rest)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 7 – ROC Curves ...")
from sklearn.preprocessing import label_binarize
y_test_bin  = label_binarize(y_test, classes=range(5))
y_score_xgb = xgb.predict_proba(X_test_s)

fig, ax = plt.subplots(figsize=(9, 7))
auc_scores = {}
line_colors = ['#2196F3','#FF9800','#F44336','#9C27B0','#4CAF50']
for i, (cls, col) in enumerate(zip(CLASS_NAMES, line_colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score_xgb[:, i])
    roc_auc = auc(fpr, tpr)
    auc_scores[cls] = roc_auc
    ax.plot(fpr, tpr, color=col, lw=2.2, label=f'{cls}  (AUC = {roc_auc:.4f})')
ax.plot([0,1],[0,1],'k--', lw=1.2, alpha=0.6)
ax.set_xlim([-0.01, 1.0])
ax.set_ylim([0.0, 1.02])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('Figure 4.7: ROC Curves — XGBoost (One-vs-Rest per Fault Class)', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10, frameon=True)
ax.grid(alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_7_roc_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved fig4_7_roc_curves.png  AUC scores: {auc_scores}")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 8 – FEATURE IMPORTANCE (Random Forest)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 8 – Feature Importance ...")
importances = rf.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]
fig, ax = plt.subplots(figsize=(11, 6))
feat_colors = ['#F44336' if importances[i] > 0.12 else
               '#FF9800' if importances[i] > 0.07 else
               '#2196F3' for i in sorted_idx]
bars = ax.bar(range(len(FEATURES)), importances[sorted_idx],
              color=feat_colors, edgecolor='white', linewidth=1.2)
for bar, imp in zip(bars, importances[sorted_idx]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{imp:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_xticks(range(len(FEATURES)))
ax.set_xticklabels([FEATURES[i] for i in sorted_idx], rotation=35, ha='right', fontsize=10)
ax.set_ylabel('Importance Score (Gini)', fontsize=12)
ax.set_title('Figure 4.8: Random Forest Feature Importance Scores', fontsize=13, fontweight='bold', pad=15)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
patches = [
    mpatches.Patch(color='#F44336', label='High importance (> 0.12)'),
    mpatches.Patch(color='#FF9800', label='Medium (0.07–0.12)'),
    mpatches.Patch(color='#2196F3', label='Lower (< 0.07)'),
]
ax.legend(handles=patches, fontsize=10, frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_8_feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_8_feature_importance.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 9 – CROSS-VALIDATION SCORES
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 9 – Cross-Validation ...")
cv_all = {'Decision Tree': cv_dt, 'Random Forest': cv_rf, 'XGBoost': cv_xgb}
fig, ax = plt.subplots(figsize=(9, 5))
colors_cv = ['#5C85D6','#E07B39','#4DB870']
for i, (clf_name, scores) in enumerate(cv_all.items()):
    ax.bar(i, scores.mean(), color=colors_cv[i], alpha=0.8, label=clf_name,
           yerr=scores.std(), capsize=8, edgecolor='white', width=0.5,
           error_kw=dict(elinewidth=2, ecolor='black'))
    ax.text(i, scores.mean() + scores.std() + 0.005,
            f'{scores.mean():.4f}\n±{scores.std():.4f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_xticks(range(3))
ax.set_xticklabels(['Decision Tree','Random Forest','XGBoost'], fontsize=12)
ax.set_ylabel('Cross-Validation Accuracy', fontsize=12)
ax.set_ylim(0, 1.12)
ax.set_title('Figure 4.9: 5-Fold Cross-Validation Accuracy with Standard Deviation', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_9_cross_validation.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_9_cross_validation.png")

# ══════════════════════════════════════════════════════════════════════════════
# ENERGY OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════════
print("Running energy optimization ...")
normal_idx  = le.transform(['Normal'])[0]
normal_mask = y_train == normal_idx
X_normal    = X_train_s[normal_mask]
y_power_tr  = data.iloc[:len(X_train)].loc[
    data.iloc[:len(X_train)]['Fault_Class'] == 'Normal', 'PV_Power']

# Rebuild mask on original train indices properly
train_df    = data.iloc[np.where(np.isin(np.arange(len(data)), 
    pd.Series(np.arange(len(data))).sample(int(0.8*len(data)), random_state=SEED).values))[0]]
normal_tr   = train_df[train_df['Fault_Class'] == 'Normal']
X_gbr       = scaler.transform(normal_tr[FEATURES].values)
y_gbr       = normal_tr['PV_Power'].values

gbr = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=SEED)
gbr.fit(X_gbr, y_gbr)

test_df = data.iloc[np.where(~np.isin(np.arange(len(data)),
    pd.Series(np.arange(len(data))).sample(int(0.8*len(data)), random_state=SEED).values))[0]]
normal_te = test_df[test_df['Fault_Class'] == 'Normal']
X_gbr_te  = scaler.transform(normal_te[FEATURES].values)
y_gbr_te  = normal_te['PV_Power'].values
y_gbr_pred = gbr.predict(X_gbr_te)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
rmse  = np.sqrt(mean_squared_error(y_gbr_te, y_gbr_pred))
mae   = mean_absolute_error(y_gbr_te, y_gbr_pred)
r2    = r2_score(y_gbr_te, y_gbr_pred)
print(f"  GBR: RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")

# BATTERY STRATEGY
STRATEGIES = {
    'Normal':         dict(charge_rate=1.0, discharge_rate=1.0, grid_tol=0.3),
    'PV Array Fault': dict(charge_rate=0.5, discharge_rate=0.8, grid_tol=0.6),
    'Inverter Fault': dict(charge_rate=0.2, discharge_rate=0.3, grid_tol=0.9),
    'Grid Anomaly':   dict(charge_rate=0.9, discharge_rate=1.0, grid_tol=0.0),
    'Sensor Fault':   dict(charge_rate=0.3, discharge_rate=0.3, grid_tol=0.5),
}
C_BAT   = 10.0          # kWh
SOC_MIN = 0.20
SOC_MAX = 0.90
TARIFF  = 0.15          # $/kWh
DT      = 1/3600        # 1 second timestep in hours

n_steps = 500
sim_data = test_df.sample(n_steps, random_state=SEED).reset_index(drop=True)
X_sim   = scaler.transform(sim_data[FEATURES].values)
pv_pred = gbr.predict(X_sim)
fault_pred = rf.predict(X_sim)
fault_names = le.inverse_transform(fault_pred)

# Synthetic load: mean load around 1500W with variation
np.random.seed(SEED)
load = np.random.normal(1500, 200, n_steps).clip(800, 2500)

soc_trace = [0.55]
grid_import = []
cost_trace  = []
bat_action_trace = []

for t in range(n_steps):
    s = STRATEGIES[fault_names[t]]
    pv = max(0, pv_pred[t])
    ld = load[t]
    soc = soc_trace[-1]
    surplus = pv - ld

    if surplus > 0:
        charge = surplus * s['charge_rate']
        bat_action = min(charge, (SOC_MAX - soc) * C_BAT * 1000)
        grid_imp = 0.0
    else:
        deficit = -surplus
        max_disch = soc * C_BAT * 1000 * s['discharge_rate']
        bat_action = -min(deficit, max_disch)
        residual   = deficit + bat_action
        grid_imp   = max(0, residual) * s['grid_tol']

    new_soc = soc + bat_action / (C_BAT * 1000 * 3600 / DT / 3600)
    new_soc = np.clip(new_soc, SOC_MIN, SOC_MAX)
    soc_trace.append(new_soc)
    grid_import.append(grid_imp)
    cost = grid_imp / 1000 * TARIFF * DT
    cost_trace.append(cost)
    bat_action_trace.append(bat_action)

grid_import = np.array(grid_import)
cost_trace  = np.array(cost_trace)
soc_trace   = np.array(soc_trace[1:])

# ══════════════════════════════════════════════════════════════════════════════
# FIG 10 – PV POWER PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 10 – PV Power Prediction ...")
idx_plot = np.arange(min(200, len(y_gbr_te)))
fig, axes = plt.subplots(2, 1, figsize=(13, 8))
ax = axes[0]
ax.plot(idx_plot, y_gbr_te[:200], color='#2196F3', lw=1.8, label='Actual PV Power', alpha=0.85)
ax.plot(idx_plot, y_gbr_pred[:200], color='#F44336', lw=1.5, linestyle='--', label='Predicted PV Power', alpha=0.9)
ax.set_ylabel('PV Power (W)', fontsize=12)
ax.set_title('Actual vs. Predicted PV Power (first 200 normal-class samples)', fontsize=12, fontweight='bold')
ax.legend(fontsize=11, frameon=False)
ax.grid(alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)

ax2 = axes[1]
residuals = y_gbr_te[:200] - y_gbr_pred[:200]
ax2.bar(idx_plot, residuals, color=np.where(residuals >= 0, '#4CAF50', '#F44336'), alpha=0.7, width=1.0)
ax2.axhline(0, color='black', lw=1.2)
ax2.set_xlabel('Sample Index', fontsize=12)
ax2.set_ylabel('Residual (W)', fontsize=12)
ax2.set_title(f'Prediction Residuals  |  RMSE={rmse:.2f} W  |  MAE={mae:.2f} W  |  R²={r2:.4f}', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3, linestyle='--')
ax2.spines[['top','right']].set_visible(False)

fig.suptitle('Figure 4.10: Gradient Boosting Regressor – PV Power Prediction Performance', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_10_pv_power_prediction.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_10_pv_power_prediction.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 11 – BATTERY SOC TRACE
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 11 – SoC Trace ...")
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
t_axis = np.arange(n_steps)

ax = axes[0]
ax.plot(t_axis, soc_trace * 100, color='#2196F3', lw=2.0)
ax.axhline(SOC_MIN * 100, color='#F44336', lw=1.5, linestyle='--', label='Min SoC (20%)')
ax.axhline(SOC_MAX * 100, color='#4CAF50', lw=1.5, linestyle='--', label='Max SoC (90%)')
ax.fill_between(t_axis, SOC_MIN*100, SOC_MAX*100, alpha=0.08, color='#2196F3')
ax.set_ylabel('Battery SoC (%)', fontsize=12)
ax.set_title('Battery State of Charge Evolution', fontsize=12, fontweight='bold')
ax.legend(fontsize=10, frameon=False)
ax.set_ylim(0, 105)
ax.grid(alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)

ax2 = axes[1]
fault_color_map = {f: i for i, f in enumerate(LABEL_ORDER)}
fault_colors_sim = [list(PALETTE.values())[fault_color_map[f]] for f in fault_names]
ax2.bar(t_axis, grid_import / 1000, color=fault_colors_sim, alpha=0.7, width=1.0)
ax2.set_xlabel('Simulation Timestep', fontsize=12)
ax2.set_ylabel('Grid Import (kW)', fontsize=12)
ax2.set_title('Grid Import per Timestep (coloured by active fault class)', fontsize=12, fontweight='bold')
handles2 = [mpatches.Patch(color=PALETTE[c], label=c) for c in LABEL_ORDER]
ax2.legend(handles=handles2, fontsize=9, loc='upper right', frameon=True, ncol=2)
ax2.grid(alpha=0.3, linestyle='--')
ax2.spines[['top','right']].set_visible(False)

fig.suptitle('Figure 4.11: Battery SoC Trajectory and Grid Import During Fault-Aware Operation',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_11_soc_and_grid.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_11_soc_and_grid.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 12 – ENERGY METRICS BY FAULT CLASS
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 12 – Energy Metrics by Fault ...")
metrics_by_fault = {}
for cls in LABEL_ORDER:
    mask = fault_names == cls
    if mask.sum() == 0:
        metrics_by_fault[cls] = dict(grid_kw=0, cost=0, soc_mean=0, n=0)
        continue
    metrics_by_fault[cls] = dict(
        grid_kw  = grid_import[mask].mean() / 1000,
        cost     = cost_trace[mask].sum() * 3600,   # scale for visibility
        soc_mean = soc_trace[mask].mean() * 100,
        n        = mask.sum(),
    )

labels_m = list(metrics_by_fault.keys())
grid_vals = [metrics_by_fault[c]['grid_kw']  for c in labels_m]
soc_vals  = [metrics_by_fault[c]['soc_mean'] for c in labels_m]
cost_vals = [metrics_by_fault[c]['cost']     for c in labels_m]

x = np.arange(len(labels_m))
width = 0.28
fig, ax = plt.subplots(figsize=(13, 6))
b1 = ax.bar(x - width, grid_vals, width, label='Avg Grid Import (kW)',
            color='#F44336', alpha=0.85, edgecolor='white')
b2 = ax.bar(x,          soc_vals, width, label='Avg Battery SoC (%)',
            color='#2196F3', alpha=0.85, edgecolor='white')

for bar, v in zip(b1, grid_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar, v in zip(b2, soc_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{v:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels([c.replace(' ', '\n') for c in labels_m], fontsize=10)
ax.set_ylabel('Value', fontsize=12)
ax.set_title('Figure 4.12: Energy Management Metrics Grouped by Detected Fault Class',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, frameon=False)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_12_energy_metrics.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_12_energy_metrics.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 13 – CUMULATIVE COST COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 13 – Cumulative Cost ...")
cum_cost_aware = np.cumsum(cost_trace)
# Baseline: always use Normal strategy
soc_b = 0.55
grid_b_list = []
s_norm = STRATEGIES['Normal']
for t in range(n_steps):
    pv = max(0, pv_pred[t])
    ld = load[t]
    surplus = pv - ld
    if surplus > 0:
        bat_action = min(surplus * s_norm['charge_rate'],
                         (SOC_MAX - soc_b) * C_BAT * 1000)
        grid_imp_b = 0.0
    else:
        deficit = -surplus
        max_disch = soc_b * C_BAT * 1000 * s_norm['discharge_rate']
        bat_action = -min(deficit, max_disch)
        residual   = deficit + bat_action
        grid_imp_b = max(0, residual) * s_norm['grid_tol']
    soc_b = np.clip(soc_b + bat_action / (C_BAT * 1000 * 3600 / DT / 3600), SOC_MIN, SOC_MAX)
    grid_b_list.append(grid_imp_b)
cost_baseline  = np.array(grid_b_list) / 1000 * TARIFF * DT
cum_cost_base  = np.cumsum(cost_baseline)

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(cum_cost_aware, color='#2196F3', lw=2.2, label='Fault-Aware Strategy')
ax.plot(cum_cost_base,  color='#F44336', lw=2.2, linestyle='--', label='Baseline (Normal-only Strategy)')
savings = (cum_cost_base[-1] - cum_cost_aware[-1])
pct     = savings / cum_cost_base[-1] * 100 if cum_cost_base[-1] > 0 else 0
ax.fill_between(np.arange(n_steps), cum_cost_aware, cum_cost_base,
                alpha=0.15, color='#4CAF50', label=f'Cost Saving: ${savings:.4f} ({pct:.1f}%)')
ax.set_xlabel('Simulation Timestep', fontsize=12)
ax.set_ylabel('Cumulative Energy Cost ($)', fontsize=12)
ax.set_title('Figure 4.13: Cumulative Energy Cost – Fault-Aware vs Baseline Strategy',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, frameon=False)
ax.grid(alpha=0.3, linestyle='--')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_13_cumulative_cost.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved fig4_13_cumulative_cost.png  Savings: ${savings:.4f} ({pct:.1f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 14 – PER-CLASS F1 HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Fig 14 – Per-class F1 ...")
per_class = {}
for name, y_pred in [('Decision Tree', y_pred_dt),
                       ('Random Forest', y_pred_rf),
                       ('XGBoost',       y_pred_xgb)]:
    f1_per = f1_score(y_test, y_pred, average=None, labels=range(5))
    per_class[name] = f1_per

df_f1 = pd.DataFrame(per_class, index=CLASS_NAMES).T
fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(df_f1, annot=True, fmt='.3f', cmap='YlOrRd',
            vmin=0.7, vmax=1.0, ax=ax, linewidths=0.5, linecolor='white',
            cbar_kws={'shrink': 0.8}, annot_kws={'size': 11, 'fontweight': 'bold'})
ax.set_title('Figure 4.14: Per-Class F1 Score Heatmap – All Three Classifiers',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Fault Class', fontsize=11)
ax.set_ylabel('Classifier', fontsize=11)
ax.tick_params(axis='x', rotation=25, labelsize=10)
ax.tick_params(axis='y', rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_14_perclass_f1.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4_14_perclass_f1.png")

# ══════════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
print("\n========== SUMMARY STATS FOR CHAPTER WRITING ==========")
for clf, vals in results.items():
    print(f"\n{clf}:")
    for k, v in vals.items():
        print(f"  {k}: {v:.4f}")

print(f"\nGBR: RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
print(f"\nAUC per class:")
for cls, a in auc_scores.items():
    print(f"  {cls}: {a:.4f}")

print(f"\nEnergy simulation ({n_steps} steps):")
print(f"  Total grid import: {grid_import.sum()/1000:.2f} Wh")
print(f"  Total cost (aware): ${cum_cost_aware[-1]:.4f}")
print(f"  Total cost (base):  ${cum_cost_base[-1]:.4f}")
print(f"  Savings: ${savings:.4f}  ({pct:.1f}%)")

print("\nEnergy by fault class:")
for cls in LABEL_ORDER:
    m = metrics_by_fault[cls]
    print(f"  {cls}: n={m['n']}, avg_grid={m['grid_kw']:.3f} kW, avg_soc={m['soc_mean']:.1f}%")

print("\nFeature importances (RF):")
for i in sorted_idx:
    print(f"  {FEATURES[i]}: {importances[i]:.4f}")

print(f"\nAll figures saved to {OUTPUT_DIR}")
print("DONE")
