#!/usr/bin/env python3
"""
FIGURE 5: THREE-WAY EPISTASIS DETAILED VISUALIZATION
====================================================

Four-panel figure showing higher-order epistatic interactions:
A) Top 10 triplets R² comparison (full vs additive models)
B) 2×2×2 cube showing 8-group survival for best triplet
C) Parallel coordinates plot showing epistatic trajectories
D) Heatmap of ΔR² for all 45 triplets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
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
print("FIGURE 5: THREE-WAY EPISTASIS VISUALIZATION")
print("="*70)

# Load three-way epistasis results
print("\nLoading three-way epistasis data...")
three_way_df = pd.read_csv('../results/three_way_epistasis.csv')
print(f"Loaded {len(three_way_df)} three-gene combinations")

# Load expression data for detailed visualization
print("\nLoading TCGA data for visualization...")
expr_full = pd.read_csv('../data/TCGA_expression.tsv', sep='\t', index_col=0)
clinical_df = pd.read_csv('../data/TCGA_clinical.tsv', sep='\t')

if 'sample' in clinical_df.columns:
    clinical_df['sample_id_std'] = clinical_df['sample'].apply(standardize_sample_id)
elif '_PATIENT' in clinical_df.columns:
    clinical_df['sample_id_std'] = clinical_df['_PATIENT'].apply(standardize_sample_id)

if 'OS.time' in clinical_df.columns:
    clinical_df['OS.time'] = clinical_df['OS.time'] / 30.44

# Get best triplet
best = three_way_df.iloc[0]
g1, g2, g3 = best['gene1'], best['gene2'], best['gene3']

print(f"\nBest triplet: {g1} + {g2} + {g3}")
print(f"R² (full): {best['r2_full']*100:.3f}%")
print(f"R² (additive): {best['r2_additive']*100:.3f}%")

# Prepare data for best triplet
genes = [g1, g2, g3]
expr_subset = expr_full.loc[genes].T
expr_subset['sample_id_std'] = expr_subset.index.map(standardize_sample_id)

merged_df = pd.merge(expr_subset, clinical_df, on='sample_id_std', how='inner')

for gene in genes:
    merged_df[gene] = pd.to_numeric(merged_df[gene], errors='coerce')

merged_df = merged_df.dropna(subset=genes + ['OS.time'])

print(f"Working with {len(merged_df)} patients")

# Categorize genes
for gene in genes:
    median = merged_df[gene].median()
    merged_df[f'{gene}_high'] = (merged_df[gene] > median).astype(int)

# Create figure
fig = plt.figure(figsize=(20, 12))

# ============================================================================
# PANEL A: Top 10 Triplets R² Comparison
# ============================================================================
ax1 = fig.add_subplot(2, 3, 1)

top_10 = three_way_df.head(10).copy()
top_10['label'] = [f"{row['gene1'][:4]}+{row['gene2'][:4]}+{row['gene3'][:4]}" 
                   for _, row in top_10.iterrows()]

x = np.arange(len(top_10))
width = 0.35

bars1 = ax1.bar(x - width/2, top_10['r2_additive']*100, width, 
               label='Additive', color='lightblue', alpha=0.7, edgecolor='black')
bars2 = ax1.bar(x + width/2, top_10['r2_full']*100, width, 
               label='Full (with epistasis)', color='darkblue', alpha=0.7, edgecolor='black')

ax1.set_xlabel('Gene Combination', fontsize=11)
ax1.set_ylabel('R² (%)', fontsize=11)
ax1.set_title('A. Top 10 Three-Gene Combinations\nFull model (with epistasis) vs Additive', 
             fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(top_10['label'], rotation=45, ha='right', fontsize=8)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# Add ΔR² annotations
for i, (idx, row) in enumerate(top_10.iterrows()):
    delta = (row['r2_full'] - row['r2_additive']) * 100
    y_pos = row['r2_full'] * 100 + 0.05
    ax1.text(i, y_pos, f'+{delta:.2f}%', ha='center', fontsize=7, color='red')

# ============================================================================
# PANEL B: 2×2×2 Cube showing 8-group survival
# ============================================================================
ax2 = fig.add_subplot(2, 3, 2, projection='3d')

# Calculate mean survival for all 8 groups
cube_data = []
for i in [0, 1]:
    for j in [0, 1]:
        for k in [0, 1]:
            group = merged_df[
                (merged_df[f'{g1}_high'] == i) &
                (merged_df[f'{g2}_high'] == j) &
                (merged_df[f'{g3}_high'] == k)
            ]
            
            if len(group) > 0:
                cube_data.append({
                    'g1': i,
                    'g2': j,
                    'g3': k,
                    'survival': group['OS.time'].mean(),
                    'n': len(group)
                })

cube_df = pd.DataFrame(cube_data)

# Plot cube vertices
x = cube_df['g1'].values
y = cube_df['g2'].values
z = cube_df['g3'].values
survival = cube_df['survival'].values

# Color by survival (normalize to 0-1)
colors = plt.cm.RdYlGn((survival - survival.min()) / (survival.max() - survival.min()))

ax2.scatter(x, y, z, c=colors, s=500, alpha=0.8, edgecolors='black', linewidth=2)

# Draw cube edges
from itertools import combinations
edges = [
    [(0,0,0), (1,0,0)], [(0,0,0), (0,1,0)], [(0,0,0), (0,0,1)],
    [(1,1,1), (0,1,1)], [(1,1,1), (1,0,1)], [(1,1,1), (1,1,0)],
    [(1,0,0), (1,1,0)], [(1,0,0), (1,0,1)],
    [(0,1,0), (1,1,0)], [(0,1,0), (0,1,1)],
    [(0,0,1), (1,0,1)], [(0,0,1), (0,1,1)]
]

for edge in edges:
    points = np.array(edge)
    ax2.plot3D(points[:,0], points[:,1], points[:,2], 'gray', alpha=0.3)

# Add survival labels
for _, row in cube_df.iterrows():
    ax2.text(row['g1'], row['g2'], row['g3'], f"{row['survival']:.1f}mo", 
            fontsize=7, ha='center')

ax2.set_xlabel(f'{g1[:6]}', fontsize=10)
ax2.set_ylabel(f'{g2[:6]}', fontsize=10)
ax2.set_zlabel(f'{g3[:6]}', fontsize=10)
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_zticks([0, 1])
ax2.set_xticklabels(['Low', 'High'])
ax2.set_yticklabels(['Low', 'High'])
ax2.set_zticklabels(['Low', 'High'])
ax2.set_title(f'B. 2×2×2 Cube: 8-Group Survival\n{g1}+{g2}+{g3}', 
             fontsize=12, fontweight='bold')

# ============================================================================
# PANEL C: Parallel Coordinates Plot
# ============================================================================
ax3 = fig.add_subplot(2, 3, 3)

# Create composite epistatic state
merged_df['epistatic_state'] = (
    merged_df[f'{g1}_high'].astype(str) + 
    merged_df[f'{g2}_high'].astype(str) + 
    merged_df[f'{g3}_high'].astype(str)
)

# Calculate mean survival for each state
state_survival = merged_df.groupby('epistatic_state')['OS.time'].mean().reset_index()
state_survival['g1'] = state_survival['epistatic_state'].str[0].astype(int)
state_survival['g2'] = state_survival['epistatic_state'].str[1].astype(int)
state_survival['g3'] = state_survival['epistatic_state'].str[2].astype(int)

# Normalize survival for coloring
survival_norm = (state_survival['OS.time'] - state_survival['OS.time'].min()) / \
                (state_survival['OS.time'].max() - state_survival['OS.time'].min())

# Plot parallel coordinates
for i, row in state_survival.iterrows():
    x = [0, 1, 2]
    y = [row['g1'], row['g2'], row['g3']]
    color = plt.cm.RdYlGn(survival_norm.iloc[i])
    
    ax3.plot(x, y, marker='o', linewidth=2, alpha=0.7, color=color,
            label=f"{row['OS.time']:.1f}mo" if i < 8 else "")

ax3.set_xticks([0, 1, 2])
ax3.set_xticklabels([g1[:8], g2[:8], g3[:8]], fontsize=10)
ax3.set_yticks([0, 1])
ax3.set_yticklabels(['Low', 'High'])
ax3.set_ylabel('Expression Level', fontsize=11)
ax3.set_title('C. Parallel Coordinates: Epistatic Trajectories\nNon-parallel lines indicate epistasis', 
             fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# Add colorbar
sm = plt.cm.ScalarMappable(cmap='RdYlGn', 
                           norm=plt.Normalize(vmin=state_survival['OS.time'].min(),
                                            vmax=state_survival['OS.time'].max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax3)
cbar.set_label('Survival (months)', fontsize=10)

# ============================================================================
# PANEL D: Heatmap of ΔR² for all triplets
# ============================================================================
ax4 = fig.add_subplot(2, 3, 4)

# Sort by ΔR²
three_way_sorted = three_way_df.sort_values('delta_r2', ascending=False)

# Take top 30 for visualization
top_30 = three_way_sorted.head(30).copy()
top_30['label'] = [f"{row['gene1'][:3]}+{row['gene2'][:3]}+{row['gene3'][:3]}" 
                   for _, row in top_30.iterrows()]

# Create matrix for heatmap (reshape if needed)
delta_r2_values = top_30['delta_r2'].values * 100

# Bar plot instead of heatmap (clearer for 1D data)
colors_bar = plt.cm.RdYlGn((delta_r2_values - delta_r2_values.min()) / 
                           (delta_r2_values.max() - delta_r2_values.min()))

y_pos = range(len(top_30))
ax4.barh(y_pos, delta_r2_values, color=colors_bar, alpha=0.8, edgecolor='black')

ax4.set_yticks(y_pos)
ax4.set_yticklabels(top_30['label'], fontsize=7)
ax4.set_xlabel('ΔR² (epistasis contribution, %)', fontsize=11)
ax4.set_title('D. Top 30 Triplets by Epistasis Contribution\nΔR² = R²(full) - R²(additive)', 
             fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')

# Invert y-axis so best is on top
ax4.invert_yaxis()

# ============================================================================
# PANEL E: R² comparison across models (additional panel)
# ============================================================================
ax5 = fig.add_subplot(2, 3, 5)

# Compare different modeling approaches
models_comparison = [
    {'model': f'{g1}\nonly', 'r2': 0.009},  # From previous analysis
    {'model': f'{g2}\nonly', 'r2': 1.418},
    {'model': f'{g1}+{g2}\nadditive', 'r2': 1.419},
    {'model': f'{g1}+{g2}\nepistasis', 'r2': 1.926},
    {'model': f'{g1}+{g2}+{g3}\nadditive', 'r2': best['r2_additive']*100},
    {'model': f'{g1}+{g2}+{g3}\nfull', 'r2': best['r2_full']*100}
]

models_df = pd.DataFrame(models_comparison)

colors_bar = ['red', 'orange', 'yellow', 'lightgreen', 'green', 'darkgreen']
bars = ax5.bar(range(len(models_df)), models_df['r2'], 
              color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)

ax5.set_xticks(range(len(models_df)))
ax5.set_xticklabels(models_df['model'], fontsize=9)
ax5.set_ylabel('R² (%)', fontsize=11)
ax5.set_title('E. Progressive Model Improvement\nFrom single gene to three-way epistasis', 
             fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

# Add values
for i, v in enumerate(models_df['r2']):
    ax5.text(i, v + 0.05, f'{v:.3f}%', ha='center', fontsize=8)

# ============================================================================
# PANEL F: Three-way interaction effect visualization
# ============================================================================
ax6 = fig.add_subplot(2, 3, 6)

# Show how survival changes with each gene combination
# Create grouped bar plot showing effect of g3 conditional on g1 and g2

conditions = [
    ('Low', 'Low'), ('Low', 'High'), ('High', 'Low'), ('High', 'High')
]

survival_matrix = []
for g1_state in [0, 1]:
    for g2_state in [0, 1]:
        # When g3 is low
        group_g3_low = merged_df[
            (merged_df[f'{g1}_high'] == g1_state) &
            (merged_df[f'{g2}_high'] == g2_state) &
            (merged_df[f'{g3}_high'] == 0)
        ]
        
        # When g3 is high
        group_g3_high = merged_df[
            (merged_df[f'{g1}_high'] == g1_state) &
            (merged_df[f'{g2}_high'] == g2_state) &
            (merged_df[f'{g3}_high'] == 1)
        ]
        
        survival_matrix.append({
            'condition': f"{['Low','High'][g1_state]}_{['Low','High'][g2_state]}",
            'g3_low': group_g3_low['OS.time'].mean() if len(group_g3_low) > 0 else np.nan,
            'g3_high': group_g3_high['OS.time'].mean() if len(group_g3_high) > 0 else np.nan
        })

survival_matrix_df = pd.DataFrame(survival_matrix)

x = np.arange(len(survival_matrix_df))
width = 0.35

bars1 = ax6.bar(x - width/2, survival_matrix_df['g3_low'], width,
               label=f'{g3} Low', color='lightcoral', alpha=0.7, edgecolor='black')
bars2 = ax6.bar(x + width/2, survival_matrix_df['g3_high'], width,
               label=f'{g3} High', color='darkgreen', alpha=0.7, edgecolor='black')

ax6.set_xlabel(f'{g1} and {g2} State', fontsize=11)
ax6.set_ylabel('Mean Survival (months)', fontsize=11)
ax6.set_title(f'F. Three-Way Interaction Effect\nEffect of {g3} depends on {g1}×{g2} context', 
             fontsize=12, fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels([f"{g1[:4]}\n{g2[:4]}\n{cond}" for cond in survival_matrix_df['condition']], 
                    fontsize=8)
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')

# Add difference annotations
for i, row in survival_matrix_df.iterrows():
    diff = row['g3_high'] - row['g3_low']
    y_pos = max(row['g3_high'], row['g3_low']) + 2
    ax6.text(i, y_pos, f'{diff:+.1f}', ha='center', fontsize=8, 
            color='green' if diff > 0 else 'red', fontweight='bold')

plt.tight_layout()
plt.savefig('../figures/31_three_way_epistasis.png', dpi=300, bbox_inches='tight')
print("\nSaved: ../figures/31_three_way_epistasis.png")
plt.close()

# Print summary
print("\n" + "="*70)
print("SUMMARY STATISTICS FOR FIGURE 5")
print("="*70)
print(f"\nBest triplet: {g1} + {g2} + {g3}")
print(f"R² (full): {best['r2_full']*100:.3f}%")
print(f"R² (additive): {best['r2_additive']*100:.3f}%")
print(f"ΔR² (epistasis): {best['delta_r2']*100:.3f}%")
print(f"N patients: {best['n_patients']}")
print(f"\nSurvival by 8-group combination:")
for _, row in cube_df.iterrows():
    state = f"{['Low','High'][int(row['g1'])]} {g1}, {['Low','High'][int(row['g2'])]} {g2}, {['Low','High'][int(row['g3'])]} {g3}"
    print(f"  {state}: {row['survival']:.2f} months (n={int(row['n'])})")
print(f"\nTop 5 triplets by ΔR²:")
for i, (_, row) in enumerate(top_30.head(5).iterrows(), 1):
    print(f"  {i}. {row['gene1']}+{row['gene2']}+{row['gene3']}: ΔR²={row['delta_r2']*100:.3f}%")

print("\n" + "="*70)
print("FIGURE 5 COMPLETE")
print("="*70)
