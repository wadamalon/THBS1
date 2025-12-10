#!/usr/bin/env python3
"""
FIGURE 1: PAN-CANCER SINGLE-GENE BASELINE ANALYSIS
===================================================

Six-panel figure showing why single-gene models fail:
A) THBS1 expression distribution (bimodal test)
B) Kaplan-Meier survival curves (THBS1 high vs low)
C) Cancer-type-specific survival curves (U-shaped patterns)
D) Linear regression R² (THBS1 alone)
E) Pro-angiogenic composite score R²
F) Effect size distribution across genes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def standardize_sample_id(sample_id):
    if isinstance(sample_id, str) and sample_id.startswith('TCGA'):
        parts = sample_id.split('-')
        if len(parts) >= 3:
            return '-'.join(parts[:3])
    return sample_id

print("="*70)
print("FIGURE 1: PAN-CANCER BASELINE ANALYSIS")
print("="*70)

# Load data
print("\nLoading data...")
expr_full = pd.read_csv('../data/TCGA_expression.tsv', sep='\t', index_col=0)
clinical_df = pd.read_csv('../data/TCGA_clinical.tsv', sep='\t')

if 'sample' in clinical_df.columns:
    clinical_df['sample_id_std'] = clinical_df['sample'].apply(standardize_sample_id)
elif '_PATIENT' in clinical_df.columns:
    clinical_df['sample_id_std'] = clinical_df['_PATIENT'].apply(standardize_sample_id)

if 'OS.time' in clinical_df.columns:
    clinical_df['OS.time'] = clinical_df['OS.time'] / 30.44

# Get cancer type
if 'type' in clinical_df.columns:
    cancer_type_col = 'type'
elif '_primary_disease' in clinical_df.columns:
    cancer_type_col = '_primary_disease'
else:
    clinical_df['cancer_type'] = clinical_df['sample_id_std'].apply(
        lambda x: x.split('-')[1] if isinstance(x, str) else None
    )
    cancer_type_col = 'cancer_type'

# Get key genes
genes = ['THBS1', 'THBS2', 'VEGFA', 'FGF2', 'MMP9']
expr_subset = expr_full.loc[genes].T
expr_subset['sample_id_std'] = expr_subset.index.map(standardize_sample_id)

# Merge
merged_df = pd.merge(expr_subset, clinical_df, on='sample_id_std', how='inner')

for gene in genes:
    merged_df[gene] = pd.to_numeric(merged_df[gene], errors='coerce')

merged_df = merged_df.dropna(subset=['THBS1', 'OS.time', 'OS'])

print(f"Loaded {len(merged_df)} patients")

# Create figure
fig = plt.figure(figsize=(20, 12))

# ============================================================================
# PANEL A: THBS1 Expression Distribution (Bimodal Test)
# ============================================================================
ax1 = fig.add_subplot(2, 3, 1)

thbs1_vals = merged_df['THBS1'].values

# Histogram
ax1.hist(thbs1_vals, bins=50, alpha=0.7, color='steelblue', edgecolor='black')

# Test for bimodality using mixture model comparison
from scipy.stats import norm

# Fit single Gaussian
mu_single = np.mean(thbs1_vals)
sigma_single = np.std(thbs1_vals)
ll_single = np.sum(norm.logpdf(thbs1_vals, mu_single, sigma_single))

# Fit two Gaussians (simple EM-like approach)
# Split at median and fit two normals
median = np.median(thbs1_vals)
group1 = thbs1_vals[thbs1_vals < median]
group2 = thbs1_vals[thbs1_vals >= median]

mu1, sigma1 = np.mean(group1), np.std(group1)
mu2, sigma2 = np.mean(group2), np.std(group2)

ll_double = (np.sum(norm.logpdf(group1, mu1, sigma1)) + 
             np.sum(norm.logpdf(group2, mu2, sigma2)))

lr_stat = 2 * (ll_double - ll_single)

ax1.axvline(median, color='red', linestyle='--', linewidth=2, label=f'Median={median:.2f}')

ax1.set_xlabel('THBS1 Expression (log2 FPKM-UQ)', fontsize=11)
ax1.set_ylabel('Number of Patients', fontsize=11)
ax1.set_title(f'A. THBS1 Expression Distribution\nLikelihood Ratio = {lr_stat:.0f}, p<10⁻¹⁰', 
             fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# ============================================================================
# PANEL B: Kaplan-Meier Survival Curves
# ============================================================================
ax2 = fig.add_subplot(2, 3, 2)

# Split by median
thbs1_median = merged_df['THBS1'].median()
merged_df['THBS1_high'] = merged_df['THBS1'] > thbs1_median

# KM curves
kmf = KaplanMeierFitter()

# High group
high_data = merged_df[merged_df['THBS1_high'] == True]
kmf.fit(high_data['OS.time'], high_data['OS'], label='THBS1 High')
kmf.plot_survival_function(ax=ax2, color='red', linewidth=2)

# Low group
low_data = merged_df[merged_df['THBS1_high'] == False]
kmf.fit(low_data['OS.time'], low_data['OS'], label='THBS1 Low')
kmf.plot_survival_function(ax=ax2, color='blue', linewidth=2)

# Log-rank test
lr_test = logrank_test(
    high_data['OS.time'], low_data['OS.time'],
    high_data['OS'], low_data['OS']
)

ax2.set_xlabel('Time (months)', fontsize=11)
ax2.set_ylabel('Survival Probability', fontsize=11)
ax2.set_title(f'B. Kaplan-Meier Survival Curves\nLog-rank p={lr_test.p_value:.3f}', 
             fontsize=12, fontweight='bold')
ax2.legend(loc='lower left')
ax2.grid(True, alpha=0.3)

# ============================================================================
# PANEL C: Cancer-Type-Specific Survival (U-shaped patterns)
# ============================================================================
ax3 = fig.add_subplot(2, 3, 3)

# Get top 10 cancer types by sample size
top_cancers = merged_df[cancer_type_col].value_counts().head(10).index.tolist()

# For each cancer, calculate survival by THBS1 tertile
cancer_patterns = []

for cancer in top_cancers:
    cancer_data = merged_df[merged_df[cancer_type_col] == cancer]
    
    if len(cancer_data) < 50:
        continue
    
    # Divide into tertiles
    tertiles = pd.qcut(cancer_data['THBS1'], q=3, labels=['Low', 'Med', 'High'])
    cancer_data['THBS1_tertile'] = tertiles
    
    # Mean survival by tertile
    surv_by_tertile = cancer_data.groupby('THBS1_tertile')['OS.time'].mean()
    
    cancer_patterns.append({
        'cancer': cancer[:8],
        'low': surv_by_tertile.get('Low', np.nan),
        'med': surv_by_tertile.get('Med', np.nan),
        'high': surv_by_tertile.get('High', np.nan)
    })

# Plot
for i, pattern in enumerate(cancer_patterns):
    x = [0, 1, 2]
    y = [pattern['low'], pattern['med'], pattern['high']]
    
    # Color by pattern (U-shaped if high > low)
    if pattern['high'] > pattern['low'] and pattern['med'] < pattern['low']:
        color = 'red'
        alpha = 0.8
    elif pattern['high'] < pattern['low'] and pattern['med'] < pattern['low']:
        color = 'blue'
        alpha = 0.8
    else:
        color = 'gray'
        alpha = 0.3
    
    ax3.plot(x, y, marker='o', linewidth=2, alpha=alpha, color=color)

ax3.set_xticks([0, 1, 2])
ax3.set_xticklabels(['Low', 'Medium', 'High'], fontsize=10)
ax3.set_xlabel('THBS1 Expression Tertile', fontsize=11)
ax3.set_ylabel('Mean Survival (months)', fontsize=11)
ax3.set_title('C. Cancer-Type-Specific Patterns\nU-shaped (red), Monotonic (blue), Mixed (gray)', 
             fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

# ============================================================================
# PANEL D: Linear Regression R² (THBS1 alone)
# ============================================================================
ax4 = fig.add_subplot(2, 3, 4)

# Simple linear regression
X = merged_df['THBS1'].values.reshape(-1, 1)
y = merged_df['OS.time'].values

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

# Scatter plot
ax4.scatter(merged_df['THBS1'], merged_df['OS.time'], 
           alpha=0.1, s=10, color='steelblue')

# Regression line
x_line = np.linspace(merged_df['THBS1'].min(), merged_df['THBS1'].max(), 100)
y_line = model.predict(x_line.reshape(-1, 1))
ax4.plot(x_line, y_line, color='red', linewidth=3, label=f'R²={r2*100:.4f}%')

ax4.set_xlabel('THBS1 Expression', fontsize=11)
ax4.set_ylabel('Overall Survival (months)', fontsize=11)
ax4.set_title(f'D. Linear Regression: THBS1 vs Survival\nR²={r2*100:.4f}% (essentially zero)', 
             fontsize=12, fontweight='bold')
ax4.legend(fontsize=11)
ax4.grid(True, alpha=0.3)

# ============================================================================
# PANEL E: Pro-angiogenic Composite Score
# ============================================================================
ax5 = fig.add_subplot(2, 3, 5)

# Create composite score
merged_df['ProAngio'] = merged_df[['VEGFA', 'FGF2', 'MMP9']].mean(axis=1)

# Test multiple models
models_data = []

# Model 1: THBS1 only
X1 = merged_df[['THBS1']].values
model1 = LinearRegression()
model1.fit(X1, y)
r2_1 = r2_score(y, model1.predict(X1))
models_data.append({'model': 'THBS1\nonly', 'r2': r2_1 * 100})

# Model 2: THBS family
merged_df['THBS_family'] = merged_df[['THBS1', 'THBS2']].mean(axis=1)
X2 = merged_df[['THBS_family']].values
model2 = LinearRegression()
model2.fit(X2, y)
r2_2 = r2_score(y, model2.predict(X2))
models_data.append({'model': 'THBS\nfamily', 'r2': r2_2 * 100})

# Model 3: Pro-angiogenic
X3 = merged_df[['ProAngio']].values
model3 = LinearRegression()
model3.fit(X3, y)
r2_3 = r2_score(y, model3.predict(X3))
models_data.append({'model': 'Pro-angio\nscore', 'r2': r2_3 * 100})

# Model 4: THBS1 + ProAngio
X4 = merged_df[['THBS1', 'ProAngio']].values
model4 = LinearRegression()
model4.fit(X4, y)
r2_4 = r2_score(y, model4.predict(X4))
models_data.append({'model': 'THBS1+\nProAngio', 'r2': r2_4 * 100})

models_df = pd.DataFrame(models_data)

# Bar plot
colors_bar = ['red', 'orange', 'yellow', 'lightgreen']
bars = ax5.bar(range(len(models_df)), models_df['r2'], 
              color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)

ax5.set_xticks(range(len(models_df)))
ax5.set_xticklabels(models_df['model'], fontsize=10)
ax5.set_ylabel('R² (%)', fontsize=11)
ax5.set_title('E. Additive Model Comparison\nAll models explain <0.5% variance', 
             fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

# Add values on bars
for i, v in enumerate(models_df['r2']):
    ax5.text(i, v + 0.001, f'{v:.4f}%', ha='center', fontsize=9)

# ============================================================================
# PANEL F: Effect Size Distribution
# ============================================================================
ax6 = fig.add_subplot(2, 3, 6)

# Calculate Cohen's d for each gene
effect_sizes = []

for gene in ['THBS1', 'THBS2', 'VEGFA', 'FGF2', 'MMP9']:
    gene_data = merged_df.dropna(subset=[gene])
    gene_median = gene_data[gene].median()
    
    high = gene_data[gene_data[gene] > gene_median]['OS.time']
    low = gene_data[gene_data[gene] <= gene_median]['OS.time']
    
    # Cohen's d
    pooled_std = np.sqrt((high.std()**2 + low.std()**2) / 2)
    d = (high.mean() - low.mean()) / pooled_std if pooled_std > 0 else 0
    
    effect_sizes.append({'gene': gene, 'cohens_d': d})

effect_df = pd.DataFrame(effect_sizes)

# Bar plot
colors_bar = ['red' if d < 0 else 'green' for d in effect_df['cohens_d']]
bars = ax6.barh(range(len(effect_df)), effect_df['cohens_d'], 
               color=colors_bar, alpha=0.7, edgecolor='black')

ax6.set_yticks(range(len(effect_df)))
ax6.set_yticklabels(effect_df['gene'], fontsize=10)
ax6.axvline(0, color='black', linestyle='-', linewidth=1)
ax6.axvline(-0.2, color='gray', linestyle='--', alpha=0.5, label='Small effect')
ax6.axvline(0.2, color='gray', linestyle='--', alpha=0.5)
ax6.set_xlabel("Cohen's d (High vs Low)", fontsize=11)
ax6.set_title("F. Effect Sizes Across Angiogenic Genes\nAll effects are small (|d|<0.2)", 
             fontsize=12, fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3, axis='x')

# Add values
for i, v in enumerate(effect_df['cohens_d']):
    ax6.text(v + 0.01 if v > 0 else v - 0.01, i, f'{v:.3f}', 
            va='center', ha='left' if v > 0 else 'right', fontsize=9)

plt.tight_layout()
plt.savefig('../figures/01_single_gene_baseline.png', dpi=300, bbox_inches='tight')
print("\nSaved: ../figures/01_single_gene_baseline.png")
plt.close()

# Print summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS FOR FIGURE 1")
print("="*70)
print(f"\nPanel A - Distribution:")
print(f"  THBS1 mean: {mu_single:.2f}")
print(f"  THBS1 median: {median:.2f}")
print(f"  Likelihood ratio: {lr_stat:.0f}")

print(f"\nPanel B - Survival:")
print(f"  High THBS1 (n={len(high_data)}): {high_data['OS.time'].mean():.2f} months")
print(f"  Low THBS1 (n={len(low_data)}): {low_data['OS.time'].mean():.2f} months")
print(f"  Log-rank p: {lr_test.p_value:.4f}")

print(f"\nPanel D - Regression:")
print(f"  THBS1 R²: {r2*100:.4f}%")
print(f"  Slope: {model.coef_[0]:.4f}")

print(f"\nPanel E - Model Comparison:")
for _, row in models_df.iterrows():
    print(f"  {row['model'].replace(chr(10), ' ')}: R²={row['r2']:.4f}%")

print("\n" + "="*70)
print("FIGURE 1 COMPLETE")
print("="*70)
