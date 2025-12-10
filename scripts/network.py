#!/usr/bin/env python3
"""
EPISTATIC NETWORK MODULE ANALYSIS
==================================

Find clusters/modules of genes that interact with each other and THBS1

Hypothesis: THBS1 is part of a functional module where genes interact
in complex ways. The MODULE (not individual genes) determines survival.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from itertools import combinations
import networkx as nx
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

def test_pairwise_epistasis(data, gene1, gene2):
    """Test epistasis between two genes"""
    test_data = data.dropna(subset=[gene1, gene2, 'OS.time'])
    
    if len(test_data) < 100:
        return None
    
    # Categorize
    g1_median = test_data[gene1].median()
    g2_median = test_data[gene2].median()
    
    test_data['g1_high'] = (test_data[gene1] > g1_median).astype(int)
    test_data['g2_high'] = (test_data[gene2] > g2_median).astype(int)
    test_data['interaction'] = test_data['g1_high'] * test_data['g2_high']
    
    y = test_data['OS.time'].values
    X = test_data[['g1_high', 'g2_high', 'interaction']].values
    
    model = LinearRegression()
    model.fit(X, y)
    r2 = r2_score(y, model.predict(X))
    
    # Interaction effect
    g00 = test_data[(test_data['g1_high']==0) & (test_data['g2_high']==0)]['OS.time'].mean()
    g01 = test_data[(test_data['g1_high']==0) & (test_data['g2_high']==1)]['OS.time'].mean()
    g10 = test_data[(test_data['g1_high']==1) & (test_data['g2_high']==0)]['OS.time'].mean()
    g11 = test_data[(test_data['g1_high']==1) & (test_data['g2_high']==1)]['OS.time'].mean()
    
    interaction_effect = g11 - (g01 + g10 - g00)
    
    return {
        'gene1': gene1,
        'gene2': gene2,
        'r2': r2,
        'interaction_effect': interaction_effect,
        'abs_effect': abs(interaction_effect)
    }

def test_three_way_epistasis(data, gene1, gene2, gene3):
    """Test 3-way epistasis (8 groups: 2×2×2)"""
    test_data = data.dropna(subset=[gene1, gene2, gene3, 'OS.time'])
    
    if len(test_data) < 200:  # Need more samples for 8 groups
        return None
    
    # Categorize all three genes
    g1_median = test_data[gene1].median()
    g2_median = test_data[gene2].median()
    g3_median = test_data[gene3].median()
    
    test_data['g1_high'] = (test_data[gene1] > g1_median).astype(int)
    test_data['g2_high'] = (test_data[gene2] > g2_median).astype(int)
    test_data['g3_high'] = (test_data[gene3] > g3_median).astype(int)
    
    # 2-way interactions
    test_data['int_12'] = test_data['g1_high'] * test_data['g2_high']
    test_data['int_13'] = test_data['g1_high'] * test_data['g3_high']
    test_data['int_23'] = test_data['g2_high'] * test_data['g3_high']
    
    # 3-way interaction
    test_data['int_123'] = test_data['g1_high'] * test_data['g2_high'] * test_data['g3_high']
    
    # Check all groups have sufficient samples
    group_counts = test_data.groupby(['g1_high', 'g2_high', 'g3_high']).size()
    if any(group_counts < 10):
        return None
    
    y = test_data['OS.time'].values
    
    # Model with 3-way interaction
    X = test_data[['g1_high', 'g2_high', 'g3_high', 
                   'int_12', 'int_13', 'int_23', 'int_123']].values
    
    model = LinearRegression()
    model.fit(X, y)
    r2 = r2_score(y, model.predict(X))
    
    # Compare to additive model
    X_add = test_data[['g1_high', 'g2_high', 'g3_high']].values
    model_add = LinearRegression()
    model_add.fit(X_add, y)
    r2_add = r2_score(y, model_add.predict(X_add))
    
    delta_r2 = r2 - r2_add
    
    return {
        'gene1': gene1,
        'gene2': gene2,
        'gene3': gene3,
        'r2_full': r2,
        'r2_additive': r2_add,
        'delta_r2': delta_r2,
        'n_patients': len(test_data)
    }

print("="*70)
print("EPISTATIC NETWORK MODULE ANALYSIS")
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

# Get top 30 genes from epistasis scan
print("Loading top genes...")
r2_df = pd.read_csv('../results/epistasis_ranked_by_r2.csv')
top_genes = r2_df.head(30)['gene'].tolist()

# Always include THBS1
if 'THBS1' not in top_genes:
    top_genes = ['THBS1'] + top_genes

print(f"Testing {len(top_genes)} genes: {', '.join(top_genes[:10])}...")

# Merge
expr_subset = expr_full.loc[top_genes].T
expr_subset['sample_id_std'] = expr_subset.index.map(standardize_sample_id)

merged_df = pd.merge(expr_subset, clinical_df, on='sample_id_std', how='inner')

for gene in top_genes:
    merged_df[gene] = pd.to_numeric(merged_df[gene], errors='coerce')

merged_df = merged_df.dropna(subset=['THBS1', 'OS.time'])

print(f"Loaded {len(merged_df)} patients")

# PART 1: Build pairwise epistasis network
print("\n" + "="*70)
print("PART 1: PAIRWISE EPISTASIS NETWORK")
print("="*70)

print(f"\nTesting all pairs ({len(top_genes)*(len(top_genes)-1)//2} combinations)...")
print("This will take a few minutes...")

pairwise_results = []

gene_pairs = list(combinations(top_genes, 2))

for i, (gene1, gene2) in enumerate(gene_pairs):
    if (i + 1) % 50 == 0:
        print(f"  Tested {i+1}/{len(gene_pairs)} pairs...")
    
    result = test_pairwise_epistasis(merged_df, gene1, gene2)
    
    if result is not None:
        pairwise_results.append(result)

print(f"  Tested {len(gene_pairs)}/{len(gene_pairs)} pairs... DONE")

pairwise_df = pd.DataFrame(pairwise_results)
pairwise_df = pairwise_df.sort_values('abs_effect', ascending=False)

print(f"\nFound {len(pairwise_df)} valid gene pairs")

# Build network
print("\nBuilding epistasis network...")

# Keep strong interactions (top 20% by abs effect)
threshold = pairwise_df['abs_effect'].quantile(0.80)
strong_interactions = pairwise_df[pairwise_df['abs_effect'] > threshold]

print(f"Strong interactions (top 20%): {len(strong_interactions)}")

# Create network graph
G = nx.Graph()

for _, row in strong_interactions.iterrows():
    G.add_edge(row['gene1'], row['gene2'], 
              weight=row['abs_effect'],
              r2=row['r2'])

print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Find communities/modules
print("\nDetecting communities...")
communities = nx.community.greedy_modularity_communities(G)

print(f"Found {len(communities)} modules:")
for i, module in enumerate(communities, 1):
    print(f"  Module {i}: {len(module)} genes - {', '.join(list(module)[:5])}{'...' if len(module) > 5 else ''}")

# Find THBS1's module
thbs1_module = None
for i, module in enumerate(communities):
    if 'THBS1' in module:
        thbs1_module = i
        thbs1_genes = list(module)
        print(f"\n✓ THBS1 is in Module {i+1} with {len(thbs1_genes)} genes:")
        print(f"  {', '.join(thbs1_genes)}")

# PART 2: Three-way epistasis in THBS1 module
print("\n" + "="*70)
print("PART 2: THREE-WAY EPISTASIS IN THBS1 MODULE")
print("="*70)

if thbs1_module is not None and len(thbs1_genes) >= 3:
    print(f"\nTesting all 3-gene combinations in THBS1's module...")
    
    three_way_results = []
    
    # All 3-gene combinations from THBS1's module
    three_combos = list(combinations(thbs1_genes, 3))
    # Limit to combinations including THBS1
    three_combos = [c for c in three_combos if 'THBS1' in c]
    
    print(f"Testing {len(three_combos)} combinations (THBS1 + 2 partners)...")
    
    for i, (g1, g2, g3) in enumerate(three_combos):
        if (i + 1) % 10 == 0:
            print(f"  Tested {i+1}/{len(three_combos)} triplets...")
        
        result = test_three_way_epistasis(merged_df, g1, g2, g3)
        
        if result is not None:
            three_way_results.append(result)
    
    print(f"  Tested {len(three_combos)}/{len(three_combos)} triplets... DONE")
    
    if len(three_way_results) > 0:
        three_way_df = pd.DataFrame(three_way_results)
        three_way_df = three_way_df.sort_values('r2_full', ascending=False)
        
        print(f"\nFound {len(three_way_df)} valid 3-gene combinations")
        
        print("\n" + "="*70)
        print("TOP 10 THREE-WAY INTERACTIONS")
        print("="*70)
        print("\nRank | Gene1     | Gene2     | Gene3     | R²(Full) | R²(Add) | ΔR²")
        print("-" * 80)
        
        for i, (idx, row) in enumerate(three_way_df.head(10).iterrows(), 1):
            g1 = row['gene1']
            g2 = row['gene2']
            g3 = row['gene3']
            r2_full = row['r2_full'] * 100
            r2_add = row['r2_additive'] * 100
            delta = row['delta_r2'] * 100
            
            print(f"{i:4d} | {g1:9s} | {g2:9s} | {g3:9s} | {r2_full:7.3f}% | {r2_add:6.3f}% | {delta:5.3f}%")
        
        # Best triplet
        best = three_way_df.iloc[0]
        
        print("\n" + "="*70)
        print(f"BEST 3-GENE COMBINATION: {best['gene1']} + {best['gene2']} + {best['gene3']}")
        print("="*70)
        print(f"R² (Full model):      {best['r2_full']*100:.3f}%")
        print(f"R² (Additive):        {best['r2_additive']*100:.3f}%")
        print(f"ΔR² (3-way epistasis): {best['delta_r2']*100:.3f}%")
        print(f"N patients:           {best['n_patients']}")
        
        if best['r2_full'] > 0.05:  # 5%
            print(f"\n✓✓✓ BREAKTHROUGH: 3-way epistasis explains {best['r2_full']*100:.1f}% of variance!")
        elif best['r2_full'] > 0.03:
            print(f"\n✓✓ Strong 3-way epistasis: {best['r2_full']*100:.1f}%")
        elif best['r2_full'] > 0.02:
            print(f"\n✓ Moderate 3-way epistasis: {best['r2_full']*100:.1f}%")
else:
    print("\nNo THBS1 module found or module too small for 3-way testing")
    three_way_df = pd.DataFrame()

# PART 3: Module-based survival prediction
print("\n" + "="*70)
print("PART 3: MODULE-BASED SURVIVAL PREDICTION")
print("="*70)

if thbs1_module is not None:
    print(f"\nTesting if THBS1 module predicts survival...")
    
    # Calculate module score (average expression of module genes)
    module_data = merged_df[thbs1_genes].mean(axis=1)
    merged_df['module_score'] = module_data
    
    # Categorize module score
    module_median = merged_df['module_score'].median()
    merged_df['module_high'] = (merged_df['module_score'] > module_median).astype(int)
    
    # Test module prediction
    X_module = merged_df[['module_high']].values
    y = merged_df['OS.time'].values
    
    model_module = LinearRegression()
    model_module.fit(X_module, y)
    r2_module = r2_score(y, model_module.predict(X_module))
    
    print(f"R² (THBS1 module average): {r2_module*100:.3f}%")
    
    # Compare to THBS1 alone
    thbs1_median = merged_df['THBS1'].median()
    merged_df['THBS1_high'] = (merged_df['THBS1'] > thbs1_median).astype(int)
    
    X_thbs1 = merged_df[['THBS1_high']].values
    model_thbs1 = LinearRegression()
    model_thbs1.fit(X_thbs1, y)
    r2_thbs1 = r2_score(y, model_thbs1.predict(X_thbs1))
    
    print(f"R² (THBS1 alone):         {r2_thbs1*100:.3f}%")
    
    if r2_module > r2_thbs1:
        improvement = (r2_module / r2_thbs1 - 1) * 100
        print(f"\n✓ Module is {improvement:.0f}% better than THBS1 alone")

# Visualizations
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig = plt.figure(figsize=(20, 12))

# Plot 1: Network graph
ax1 = fig.add_subplot(2, 3, 1)

pos = nx.spring_layout(G, seed=42)
node_colors = ['red' if node == 'THBS1' else 'lightblue' for node in G.nodes()]
node_sizes = [1000 if node == 'THBS1' else 300 for node in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax1)
nx.draw_networkx_labels(G, pos, font_size=8, ax=ax1)
nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax1)

ax1.set_title(f'Epistasis Network\n({G.number_of_nodes()} genes, {G.number_of_edges()} edges)', 
             fontsize=12)
ax1.axis('off')

# Plot 2: Degree distribution
ax2 = fig.add_subplot(2, 3, 2)

degrees = [G.degree(node) for node in G.nodes()]
ax2.hist(degrees, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
ax2.set_xlabel('Node Degree', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title('Network Degree Distribution', fontsize=12)
ax2.grid(True, alpha=0.3, axis='y')

# Plot 3: Top pairwise interactions
ax3 = fig.add_subplot(2, 3, 3)

top_15_pairs = pairwise_df.head(15)
colors = ['red' if e < 0 else 'green' for e in top_15_pairs['interaction_effect']]

y_pos = range(len(top_15_pairs))
ax3.barh(y_pos, top_15_pairs['abs_effect'], color=colors, alpha=0.7)
ax3.set_yticks(y_pos)
ax3.set_yticklabels([f"{row['gene1'][:6]}-{row['gene2'][:6]}" 
                      for _, row in top_15_pairs.iterrows()], fontsize=8)
ax3.set_xlabel('|Interaction Effect| (months)', fontsize=11)
ax3.set_title('Top 15 Pairwise Interactions', fontsize=12)
ax3.grid(True, alpha=0.3, axis='x')

# Plot 4: Module sizes
ax4 = fig.add_subplot(2, 3, 4)

module_sizes = [len(m) for m in communities]
ax4.bar(range(1, len(module_sizes)+1), module_sizes, 
       color='purple', alpha=0.7, edgecolor='black')

# Highlight THBS1 module
if thbs1_module is not None:
    ax4.bar([thbs1_module+1], [module_sizes[thbs1_module]], 
           color='red', alpha=0.7, edgecolor='black', label='THBS1 module')

ax4.set_xlabel('Module Number', fontsize=11)
ax4.set_ylabel('Number of Genes', fontsize=11)
ax4.set_title('Module Sizes', fontsize=12)
if thbs1_module is not None:
    ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

# Plot 5: 3-way R² distribution (if available)
ax5 = fig.add_subplot(2, 3, 5)

if len(three_way_df) > 0:
    ax5.hist(three_way_df['r2_full']*100, bins=20, 
            alpha=0.7, color='orange', edgecolor='black', label='Full model')
    ax5.hist(three_way_df['r2_additive']*100, bins=20, 
            alpha=0.5, color='blue', edgecolor='black', label='Additive')
    ax5.set_xlabel('R² (%)', fontsize=11)
    ax5.set_ylabel('Frequency', fontsize=11)
    ax5.set_title('3-Way Epistasis: Full vs Additive', fontsize=12)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
else:
    ax5.text(0.5, 0.5, 'No 3-way epistasis data', 
            ha='center', va='center', fontsize=12)
    ax5.axis('off')

# Plot 6: Model comparison
ax6 = fig.add_subplot(2, 3, 6)

models = ['THBS1\nonly']
r2_values = [r2_thbs1*100 if 'r2_thbs1' in locals() else 0.01]

if 'r2_module' in locals():
    models.append('Module\naverage')
    r2_values.append(r2_module*100)

if len(three_way_df) > 0:
    models.append('Best\n3-way')
    r2_values.append(three_way_df.iloc[0]['r2_full']*100)

colors_bar = ['red', 'yellow', 'green'][:len(models)]
ax6.bar(models, r2_values, color=colors_bar, alpha=0.7, edgecolor='black')
ax6.set_ylabel('R² (%)', fontsize=11)
ax6.set_title('Model Comparison', fontsize=12)
ax6.grid(True, alpha=0.3, axis='y')

for i, v in enumerate(r2_values):
    ax6.text(i, v + 0.05, f'{v:.2f}%', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('../figures/30_network_module_epistasis.png', dpi=300, bbox_inches='tight')
print("\nSaved: ../figures/30_network_module_epistasis.png")
plt.close()

# Save results
pairwise_df.to_csv('../results/pairwise_epistasis_network.csv', index=False)
print("Saved: ../results/pairwise_epistasis_network.csv")

if len(three_way_df) > 0:
    three_way_df.to_csv('../results/three_way_epistasis.csv', index=False)
    print("Saved: ../results/three_way_epistasis.csv")

print("\n" + "="*70)
print("NETWORK MODULE ANALYSIS COMPLETE")
print("="*70)
