#!/usr/bin/env python3
"""
CANCER-TYPE-SPECIFIC EPISTASIS ANALYSIS
========================================

Test if THBS1's epistatic partner changes by cancer type

Hypothesis: Pan-cancer R² is low because different cancers use different
THBS1 partners. Within each cancer type, R² should be much higher.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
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

def test_epistasis_in_cancer_type(data, gene_name):
    """Test THBS1 × Gene epistasis in a specific cancer type"""
    if gene_name not in data.columns:
        return None
    
    test_data = data.dropna(subset=[gene_name, 'THBS1', 'OS.time'])
    
    if len(test_data) < 50:  # Need minimum sample size
        return None
    
    # Categorize
    thbs1_median = test_data['THBS1'].median()
    gene_median = test_data[gene_name].median()
    
    test_data['THBS1_high'] = (test_data['THBS1'] > thbs1_median).astype(int)
    test_data['gene_high'] = (test_data[gene_name] > gene_median).astype(int)
    test_data['interaction'] = test_data['THBS1_high'] * test_data['gene_high']
    
    # Check group sizes
    group_sizes = test_data.groupby(['THBS1_high', 'gene_high']).size()
    if any(group_sizes < 10):  # Need at least 10 per group
        return None
    
    y = test_data['OS.time'].values
    
    # Epistasis model
    X = test_data[['THBS1_high', 'gene_high', 'interaction']].values
    model = LinearRegression()
    model.fit(X, y)
    r2 = r2_score(y, model.predict(X))
    
    # Survival by group
    g00 = test_data[(test_data['THBS1_high']==0) & (test_data['gene_high']==0)]['OS.time'].mean()
    g01 = test_data[(test_data['THBS1_high']==0) & (test_data['gene_high']==1)]['OS.time'].mean()
    g10 = test_data[(test_data['THBS1_high']==1) & (test_data['gene_high']==0)]['OS.time'].mean()
    g11 = test_data[(test_data['THBS1_high']==1) & (test_data['gene_high']==1)]['OS.time'].mean()
    
    interaction_effect = g11 - (g01 + g10 - g00)
    
    # F-test for interaction
    try:
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import anova_lm
        
        model_full = ols('Q("OS.time") ~ C(THBS1_high) + C(gene_high) + C(THBS1_high):C(gene_high)', 
                        data=test_data).fit()
        interaction_pval = model_full.pvalues.iloc[-1]
    except:
        interaction_pval = 1.0
    
    return {
        'gene': gene_name,
        'r2': r2,
        'interaction_effect': interaction_effect,
        'interaction_pval': interaction_pval,
        'n_patients': len(test_data),
        'surv_00': g00,
        'surv_01': g01,
        'surv_10': g10,
        'surv_11': g11
    }

print("="*70)
print("CANCER-TYPE-SPECIFIC EPISTASIS ANALYSIS")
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

# Get cancer types
if 'type' in clinical_df.columns:
    cancer_type_col = 'type'
elif '_primary_disease' in clinical_df.columns:
    cancer_type_col = '_primary_disease'
elif 'cancer_type' in clinical_df.columns:
    cancer_type_col = 'cancer_type'
else:
    # Try to extract from sample ID
    clinical_df['cancer_type'] = clinical_df['sample_id_std'].apply(lambda x: x.split('-')[1] if isinstance(x, str) else None)
    cancer_type_col = 'cancer_type'

# Get top 20 genes from pan-cancer analysis
print("\nLoading top genes from pan-cancer epistasis scan...")
r2_df = pd.read_csv('../results/epistasis_ranked_by_r2.csv')
top_genes = r2_df.head(20)['gene'].tolist()

print(f"Testing top 20 genes: {', '.join(top_genes[:10])}...")

# Merge expression with clinical
expr_subset = expr_full.loc[['THBS1'] + top_genes].T
expr_subset['sample_id_std'] = expr_subset.index.map(standardize_sample_id)

merged_df = pd.merge(expr_subset, clinical_df, on='sample_id_std', how='inner')

# Ensure numeric
for gene in ['THBS1'] + top_genes:
    merged_df[gene] = pd.to_numeric(merged_df[gene], errors='coerce')

merged_df = merged_df.dropna(subset=['THBS1', 'OS.time', cancer_type_col])

print(f"Loaded {len(merged_df)} patients")

# Get cancer types with sufficient samples
cancer_counts = merged_df[cancer_type_col].value_counts()
cancer_types = cancer_counts[cancer_counts >= 100].index.tolist()

print(f"\nFound {len(cancer_types)} cancer types with ≥100 patients")
print(f"Top 10: {', '.join(cancer_types[:10])}")

# For each cancer type, find best THBS1 partner
print("\n" + "="*70)
print("SCANNING EACH CANCER TYPE")
print("="*70)

cancer_results = []

for cancer_type in cancer_types:
    cancer_data = merged_df[merged_df[cancer_type_col] == cancer_type]
    
    print(f"\n{cancer_type} (n={len(cancer_data)}):")
    
    gene_results = []
    
    for gene in top_genes:
        result = test_epistasis_in_cancer_type(cancer_data, gene)
        if result is not None:
            gene_results.append(result)
    
    if len(gene_results) == 0:
        continue
    
    # Sort by R²
    gene_results_df = pd.DataFrame(gene_results)
    gene_results_df = gene_results_df.sort_values('r2', ascending=False)
    
    # Best gene for this cancer type
    best = gene_results_df.iloc[0]
    
    print(f"  Best partner: {best['gene']}")
    print(f"  R² = {best['r2']*100:.2f}%")
    print(f"  Interaction effect = {best['interaction_effect']:+.2f} months")
    print(f"  P-value = {best['interaction_pval']:.2e}")
    
    cancer_results.append({
        'cancer_type': cancer_type,
        'n_patients': len(cancer_data),
        'best_gene': best['gene'],
        'best_r2': best['r2'],
        'interaction_effect': best['interaction_effect'],
        'interaction_pval': best['interaction_pval'],
        'surv_00': best['surv_00'],
        'surv_01': best['surv_01'],
        'surv_10': best['surv_10'],
        'surv_11': best['surv_11']
    })

cancer_results_df = pd.DataFrame(cancer_results)
cancer_results_df = cancer_results_df.sort_values('best_r2', ascending=False)

# Summary
print("\n" + "="*70)
print("SUMMARY: BEST THBS1 PARTNER BY CANCER TYPE")
print("="*70)
print("\nRank | Cancer    | N     | Best Gene  | R²      | Effect   | Pattern")
print("-" * 80)

for i, (idx, row) in enumerate(cancer_results_df.head(20).iterrows(), 1):
    cancer = row['cancer_type'][:8]
    n = row['n_patients']
    gene = row['best_gene']
    r2 = row['best_r2'] * 100
    effect = row['interaction_effect']
    
    # Pattern
    if row['surv_11'] < row['surv_00'] and effect < 0:
        pattern = "BREAKDOWN"
    elif row['surv_11'] > row['surv_00'] and effect > 0:
        pattern = "SYNERGY"
    else:
        pattern = "MIXED"
    
    print(f"{i:4d} | {cancer:9s} | {n:5d} | {gene:10s} | {r2:6.2f}% | {effect:+7.2f} | {pattern}")

# Check if partners are cancer-type-specific
print("\n" + "="*70)
print("PARTNER DIVERSITY ANALYSIS")
print("="*70)

partner_counts = cancer_results_df['best_gene'].value_counts()
print(f"\nUnique partners: {len(partner_counts)}")
print(f"Most common partners:")
for gene, count in partner_counts.head(10).items():
    print(f"  {gene:12s}: {count} cancer types")

# Calculate weighted average R²
weighted_r2 = (cancer_results_df['best_r2'] * cancer_results_df['n_patients']).sum() / cancer_results_df['n_patients'].sum()

print(f"\nWeighted average R² (best partner per cancer): {weighted_r2*100:.2f}%")
print(f"Pan-cancer R² (S100A1): 1.93%")

if weighted_r2 > 0.05:
    print(f"\n✓✓✓ HUGE IMPROVEMENT: {weighted_r2*100:.1f}% vs 1.9% pan-cancer!")
    print("Cancer-type-specific partners are KEY!")
elif weighted_r2 > 0.03:
    print(f"\n✓✓ Strong improvement: {weighted_r2*100:.1f}% vs 1.9% pan-cancer")
elif weighted_r2 > 0.02:
    print(f"\n✓ Moderate improvement: {weighted_r2*100:.1f}% vs 1.9% pan-cancer")
else:
    print(f"\n~ Marginal improvement: {weighted_r2*100:.1f}% vs 1.9% pan-cancer")

# Visualize
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig = plt.figure(figsize=(20, 12))

# Plot 1: R² by cancer type
ax1 = fig.add_subplot(2, 3, 1)

top_15 = cancer_results_df.head(15)
colors = ['red' if r < 0 else 'green' for r in top_15['interaction_effect']]

y_pos = range(len(top_15))
ax1.barh(y_pos, top_15['best_r2']*100, color=colors, alpha=0.7)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([f"{row['cancer_type'][:8]} ({row['best_gene']})" 
                      for _, row in top_15.iterrows()], fontsize=9)
ax1.axvline(1.93, color='blue', linestyle='--', linewidth=2, label='Pan-cancer (1.93%)')
ax1.set_xlabel('R² (%)', fontsize=11)
ax1.set_title('Best THBS1 Partner by Cancer Type', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='x')

# Plot 2: Partner diversity
ax2 = fig.add_subplot(2, 3, 2)

partner_counts_plot = partner_counts.head(10)
ax2.bar(range(len(partner_counts_plot)), partner_counts_plot.values, 
       color='steelblue', alpha=0.7, edgecolor='black')
ax2.set_xticks(range(len(partner_counts_plot)))
ax2.set_xticklabels(partner_counts_plot.index, rotation=45, ha='right', fontsize=9)
ax2.set_ylabel('Number of Cancer Types', fontsize=11)
ax2.set_title('Most Common THBS1 Partners', fontsize=12)
ax2.grid(True, alpha=0.3, axis='y')

# Plot 3: R² distribution
ax3 = fig.add_subplot(2, 3, 3)

ax3.hist(cancer_results_df['best_r2']*100, bins=20, 
        alpha=0.7, color='purple', edgecolor='black')
ax3.axvline(1.93, color='blue', linestyle='--', linewidth=2, label='Pan-cancer')
ax3.axvline(weighted_r2*100, color='red', linestyle='--', linewidth=2, 
           label=f'Cancer-specific mean ({weighted_r2*100:.1f}%)')
ax3.set_xlabel('R² (%)', fontsize=11)
ax3.set_ylabel('Number of Cancer Types', fontsize=11)
ax3.set_title('Distribution of Best R² per Cancer', fontsize=12)
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Sample size vs R²
ax4 = fig.add_subplot(2, 3, 4)

ax4.scatter(cancer_results_df['n_patients'], cancer_results_df['best_r2']*100,
           alpha=0.6, s=100, c='steelblue')

# Add trend line
z = np.polyfit(cancer_results_df['n_patients'], cancer_results_df['best_r2']*100, 1)
p = np.poly1d(z)
x_line = np.linspace(cancer_results_df['n_patients'].min(), 
                    cancer_results_df['n_patients'].max(), 100)
ax4.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.5)

# Label top 5
for _, row in cancer_results_df.head(5).iterrows():
    ax4.text(row['n_patients'], row['best_r2']*100, 
            row['cancer_type'][:6], fontsize=8, ha='right')

ax4.set_xlabel('Number of Patients', fontsize=11)
ax4.set_ylabel('Best R² (%)', fontsize=11)
ax4.set_title('Sample Size vs R²', fontsize=12)
ax4.grid(True, alpha=0.3)

# Plot 5: Interaction effect distribution
ax5 = fig.add_subplot(2, 3, 5)

ax5.hist(cancer_results_df['interaction_effect'], bins=20, 
        alpha=0.7, color='orange', edgecolor='black')
ax5.axvline(0, color='red', linestyle='--', linewidth=2, label='No effect')
ax5.set_xlabel('Interaction Effect (months)', fontsize=11)
ax5.set_ylabel('Number of Cancer Types', fontsize=11)
ax5.set_title('Distribution of Interaction Effects', fontsize=12)
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

# Plot 6: Heatmap of top cancer × gene
ax6 = fig.add_subplot(2, 3, 6)

# Create matrix of cancer types × genes
top_cancers = cancer_results_df.head(10)['cancer_type'].tolist()
top_partners = partner_counts.head(10).index.tolist()

# For each cancer, get R² for each partner gene
matrix_data = []
for cancer in top_cancers:
    cancer_data = merged_df[merged_df[cancer_type_col] == cancer]
    row = []
    for gene in top_partners:
        result = test_epistasis_in_cancer_type(cancer_data, gene)
        if result is not None:
            row.append(result['r2'] * 100)
        else:
            row.append(0)
    matrix_data.append(row)

matrix = np.array(matrix_data)

sns.heatmap(matrix, annot=True, fmt='.1f', cmap='YlOrRd', 
           xticklabels=top_partners, 
           yticklabels=[c[:8] for c in top_cancers],
           ax=ax6, cbar_kws={'label': 'R² (%)'})

ax6.set_title('R² Heatmap: Cancer × Gene', fontsize=12)

plt.tight_layout()
plt.savefig('../figures/29_cancer_specific_epistasis.png', dpi=300, bbox_inches='tight')
print("\nSaved: ../figures/29_cancer_specific_epistasis.png")
plt.close()

# Save results
cancer_results_df.to_csv('../results/cancer_specific_epistasis.csv', index=False)
print("Saved: ../results/cancer_specific_epistasis.csv")

print("\n" + "="*70)
print("CANCER-TYPE-SPECIFIC ANALYSIS COMPLETE")
print("="*70)
