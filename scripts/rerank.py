#!/usr/bin/env python3
"""
RE-RANK EPISTASIS RESULTS BY R²
Find gene that MAXIMIZES variance explained when combined with THBS1
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

def standardize_sample_id(sample_id):
    if isinstance(sample_id, str) and sample_id.startswith('TCGA'):
        parts = sample_id.split('-')
        if len(parts) >= 3:
            return '-'.join(parts[:3])
    return sample_id

print("="*70)
print("RE-RANKING BY R²: FINDING MAXIMUM VARIANCE EXPLAINED")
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

# Load previous epistasis results
print("Loading previous epistasis scan results...")
results_df = pd.read_csv('../results/epistasis_scan_full_results.csv')

print(f"Loaded {len(results_df)} genes from previous scan")

# For top 50 genes by p-value, calculate R² for epistasis model
print("\nCalculating R² for top 50 genes by p-value...")

top_50 = results_df.nsmallest(50, 'interaction_pval')

r2_results = []

for idx, row in top_50.iterrows():
    gene = row['gene']
    
    # Get expression data
    if gene not in expr_full.index or 'THBS1' not in expr_full.index:
        continue
    
    gene_expr = expr_full.loc[[gene, 'THBS1']].T
    gene_expr['sample_id_std'] = gene_expr.index.map(standardize_sample_id)
    
    merged = pd.merge(gene_expr, clinical_df, on='sample_id_std', how='inner')
    merged[gene] = pd.to_numeric(merged[gene], errors='coerce')
    merged['THBS1'] = pd.to_numeric(merged['THBS1'], errors='coerce')
    merged = merged.dropna(subset=[gene, 'THBS1', 'OS.time'])
    
    if len(merged) < 100:
        continue
    
    # Categorize
    thbs1_median = merged['THBS1'].median()
    gene_median = merged[gene].median()
    
    merged['THBS1_high'] = (merged['THBS1'] > thbs1_median).astype(int)
    merged['gene_high'] = (merged[gene] > gene_median).astype(int)
    merged['interaction'] = merged['THBS1_high'] * merged['gene_high']
    
    y = merged['OS.time'].values
    
    # Model 1: THBS1 only
    X1 = merged[['THBS1_high']].values
    model1 = LinearRegression()
    model1.fit(X1, y)
    r2_thbs1 = r2_score(y, model1.predict(X1))
    
    # Model 2: Gene only
    X2 = merged[['gene_high']].values
    model2 = LinearRegression()
    model2.fit(X2, y)
    r2_gene = r2_score(y, model2.predict(X2))
    
    # Model 3: Additive
    X3 = merged[['THBS1_high', 'gene_high']].values
    model3 = LinearRegression()
    model3.fit(X3, y)
    r2_additive = r2_score(y, model3.predict(X3))
    
    # Model 4: Epistasis (with interaction)
    X4 = merged[['THBS1_high', 'gene_high', 'interaction']].values
    model4 = LinearRegression()
    model4.fit(X4, y)
    r2_epistasis = r2_score(y, model4.predict(X4))
    
    # Calculate survival by group
    g00 = merged[(merged['THBS1_high']==0) & (merged['gene_high']==0)]['OS.time'].mean()
    g01 = merged[(merged['THBS1_high']==0) & (merged['gene_high']==1)]['OS.time'].mean()
    g10 = merged[(merged['THBS1_high']==1) & (merged['gene_high']==0)]['OS.time'].mean()
    g11 = merged[(merged['THBS1_high']==1) & (merged['gene_high']==1)]['OS.time'].mean()
    
    # Interaction effect
    additive_expected = g01 + g10 - g00
    interaction_effect = g11 - additive_expected
    
    r2_results.append({
        'gene': gene,
        'r2_thbs1_only': r2_thbs1,
        'r2_gene_only': r2_gene,
        'r2_additive': r2_additive,
        'r2_epistasis': r2_epistasis,
        'delta_r2_epistasis': r2_epistasis - r2_additive,
        'interaction_pval': row['interaction_pval'],
        'interaction_effect': interaction_effect,
        'surv_00': g00,
        'surv_01': g01,
        'surv_10': g10,
        'surv_11': g11,
        'n_patients': len(merged)
    })

r2_df = pd.DataFrame(r2_results)

# Sort by R² epistasis
r2_df = r2_df.sort_values('r2_epistasis', ascending=False)

print("\n" + "="*70)
print("TOP 20 GENES BY R² (EPISTASIS MODEL)")
print("="*70)
print("\nRank | Gene      | R²(Epist) | R²(Add) | ΔR²    | P-value    | Effect")
print("-" * 80)

for i, (idx, row) in enumerate(r2_df.head(20).iterrows(), 1):
    gene = row['gene']
    r2_epi = row['r2_epistasis'] * 100
    r2_add = row['r2_additive'] * 100
    delta = row['delta_r2_epistasis'] * 100
    pval = row['interaction_pval']
    effect = row['interaction_effect']
    
    print(f"{i:4d} | {gene:9s} | {r2_epi:8.4f}% | {r2_add:7.4f}% | {delta:6.4f}% | {pval:10.2e} | {effect:+6.2f}")

# Best gene
best = r2_df.iloc[0]

print("\n" + "="*70)
print(f"BEST GENE FOR MAXIMUM R²: {best['gene']}")
print("="*70)
print(f"R² (THBS1 only):       {best['r2_thbs1_only']*100:.4f}%")
print(f"R² (Gene only):        {best['r2_gene_only']*100:.4f}%")
print(f"R² (Additive):         {best['r2_additive']*100:.4f}%")
print(f"R² (Epistasis):        {best['r2_epistasis']*100:.4f}%")
print(f"\nΔR² from epistasis:    {best['delta_r2_epistasis']*100:.4f}%")
print(f"Interaction P-value:   {best['interaction_pval']:.3e}")
print(f"Interaction effect:    {best['interaction_effect']:+.2f} months")
print(f"\nSurvival by group:")
print(f"  Low THBS1 + Low {best['gene']:<8s}: {best['surv_00']:.2f} months")
print(f"  Low THBS1 + High {best['gene']:<8s}: {best['surv_01']:.2f} months")
print(f"  High THBS1 + Low {best['gene']:<8s}: {best['surv_10']:.2f} months")
print(f"  High THBS1 + High {best['gene']:<8s}: {best['surv_11']:.2f} months")

# Check if hybrid breakdown pattern
if best['surv_11'] < best['surv_00'] and best['interaction_effect'] < 0:
    print(f"\n✓✓✓ HYBRID BREAKDOWN: Both high → WORST survival!")
elif best['surv_11'] > best['surv_00'] and best['interaction_effect'] > 0:
    print(f"\n✓ SYNERGISTIC: Both high → BEST survival")

# Compare to previous models
print("\n" + "="*70)
print("COMPARISON TO PREVIOUS MODELS")
print("="*70)
print(f"State Space:              R² = 0.0435%")
print(f"Cascade:                  R² = 0.4943%")
print(f"Criticality (planned):    R² = ???")
print(f"Epistasis ({best['gene']}):  R² = {best['r2_epistasis']*100:.4f}%")

if best['r2_epistasis'] > 0.01:
    improvement = best['r2_epistasis'] / 0.004943
    print(f"\n✓✓✓ {improvement:.1f}× BETTER than cascade model!")
elif best['r2_epistasis'] > 0.005:
    print(f"\n✓ Modest improvement")
else:
    print(f"\n~ Marginal improvement")

# Save results
r2_df.to_csv('../results/epistasis_ranked_by_r2.csv', index=False)
print(f"\nResults saved to: ../results/epistasis_ranked_by_r2.csv")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
