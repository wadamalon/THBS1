#!/usr/bin/env python3
"""
GENOME-WIDE EPISTASIS SCAN FOR THBS1 PARTNER
=============================================

Inspired by rice hybrid breakdown: THB1 + THB2 → death

Hypothesis: THBS1 requires a COMPLEMENTARY GENE for its effect on survival.
Like rice, either gene alone is fine, but TOGETHER they're lethal.

Strategy:
1. For each gene in genome (or top 1000 variable genes)
2. Create 2×2 contingency: (THBS1 low/high) × (Gene low/high)
3. Test for EPISTASIS: Does interaction effect exceed additive effects?
4. Find gene with strongest THBS1 interaction

Expected result: One gene shows massive epistasis (p < 10^-10)
That gene is the "THB2" to THBS1's "THB1"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def standardize_sample_id(sample_id):
    """Standardize TCGA sample IDs"""
    if isinstance(sample_id, str) and sample_id.startswith('TCGA'):
        parts = sample_id.split('-')
        if len(parts) >= 3:
            return '-'.join(parts[:3])
    return sample_id

class EpistasisScanner:
    """
    Scan genome for genes showing epistatic interaction with THBS1
    """
    
    def __init__(self, expression_path, clinical_path, top_n_genes=1000):
        print("="*70)
        print("GENOME-WIDE EPISTASIS SCAN")
        print("Finding THBS1's Complementary Partner (THB2 equivalent)")
        print("="*70)
        
        # Load expression data
        print("\nLoading TCGA expression data...")
        self.expr_full = pd.read_csv(expression_path, sep='\t', index_col=0)
        print(f"Loaded {len(self.expr_full)} genes × {len(self.expr_full.columns)} samples")
        
        # Select top variable genes (most informative)
        print(f"\nSelecting top {top_n_genes} most variable genes...")
        gene_variance = self.expr_full.var(axis=1)
        top_genes = gene_variance.nlargest(top_n_genes).index.tolist()
        
        # Always include THBS family and angiogenic genes
        priority_genes = ['THBS1', 'THBS2', 'VEGFA', 'MMP9', 'CD36', 'CD47', 
                         'ITGAV', 'ITGB1', 'FGF2', 'PDGFB', 'HIF1A', 'ANGPT1', 
                         'ANGPT2', 'KDR', 'FLT1', 'NRP1', 'PECAM1', 'VWF',
                         'TP53', 'EGFR', 'KRAS', 'PIK3CA', 'PTEN']
        
        for gene in priority_genes:
            if gene in self.expr_full.index and gene not in top_genes:
                top_genes.append(gene)
        
        self.candidate_genes = [g for g in top_genes if g in self.expr_full.index and g != 'THBS1']
        
        print(f"Testing {len(self.candidate_genes)} genes for epistasis with THBS1")
        
        # Subset to candidate genes + THBS1
        genes_to_use = ['THBS1'] + self.candidate_genes
        self.expr_subset = self.expr_full.loc[genes_to_use].T
        self.expr_subset['sample_id_std'] = self.expr_subset.index.map(standardize_sample_id)
        
        # Load clinical data
        print("\nLoading clinical data...")
        self.clinical_df = pd.read_csv(clinical_path, sep='\t')
        
        if 'sample' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['sample'].apply(standardize_sample_id)
        elif '_PATIENT' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['_PATIENT'].apply(standardize_sample_id)
        
        if 'OS.time' in self.clinical_df.columns:
            self.clinical_df['OS.time'] = self.clinical_df['OS.time'] / 30.44
        
        # Merge
        self.merged_df = pd.merge(self.expr_subset, self.clinical_df, 
                                   on='sample_id_std', how='inner')
        
        # Ensure numeric
        for gene in genes_to_use:
            self.merged_df[gene] = pd.to_numeric(self.merged_df[gene], errors='coerce')
        
        self.merged_df = self.merged_df.dropna(subset=['THBS1', 'OS.time'])
        
        print(f"Final dataset: {len(self.merged_df)} patients")
        
        # Categorize THBS1 (median split)
        thbs1_median = self.merged_df['THBS1'].median()
        self.merged_df['THBS1_high'] = (self.merged_df['THBS1'] > thbs1_median).astype(int)
        
        print(f"\nTHBS1 groups:")
        print(f"  Low (≤{thbs1_median:.2f}): {(~self.merged_df['THBS1_high'].astype(bool)).sum()} patients")
        print(f"  High (>{thbs1_median:.2f}): {self.merged_df['THBS1_high'].sum()} patients")
    
    def test_epistasis(self, gene_name):
        """
        Test for epistatic interaction between THBS1 and another gene
        
        Model: Survival ~ THBS1 + Gene + THBS1×Gene
        
        Epistasis exists if interaction term is significant AND large
        """
        data = self.merged_df.copy()
        
        # Skip if gene has too many missing values
        if data[gene_name].isna().sum() > len(data) * 0.1:
            return None
        
        data = data.dropna(subset=[gene_name])
        
        if len(data) < 100:
            return None
        
        # Categorize gene (median split)
        gene_median = data[gene_name].median()
        data['gene_high'] = (data[gene_name] > gene_median).astype(int)
        
        # Create 2×2 groups
        # Group 1: Low THBS1, Low Gene
        # Group 2: Low THBS1, High Gene
        # Group 3: High THBS1, Low Gene
        # Group 4: High THBS1, High Gene
        
        group_00 = data[(data['THBS1_high'] == 0) & (data['gene_high'] == 0)]
        group_01 = data[(data['THBS1_high'] == 0) & (data['gene_high'] == 1)]
        group_10 = data[(data['THBS1_high'] == 1) & (data['gene_high'] == 0)]
        group_11 = data[(data['THBS1_high'] == 1) & (data['gene_high'] == 1)]
        
        # Need at least 20 patients per group
        if any(len(g) < 20 for g in [group_00, group_01, group_10, group_11]):
            return None
        
        # Survival means for each group
        surv_00 = group_00['OS.time'].mean()
        surv_01 = group_01['OS.time'].mean()
        surv_10 = group_10['OS.time'].mean()
        surv_11 = group_11['OS.time'].mean()
        
        # Calculate interaction effect
        # Additive expectation: E[11] = E[00] + (E[01] - E[00]) + (E[10] - E[00])
        #                             = E[01] + E[10] - E[00]
        additive_expected = surv_01 + surv_10 - surv_00
        
        # Interaction = Observed - Expected
        interaction_effect = surv_11 - additive_expected
        
        # Test via ANOVA with interaction term
        try:
            # Linear regression: Survival ~ THBS1 + Gene + THBS1:Gene
            model_full = ols('Q("OS.time") ~ C(THBS1_high) + C(gene_high) + C(THBS1_high):C(gene_high)', 
                            data=data).fit()
            
            # Get interaction p-value
            # The interaction term is the last term in the model
            interaction_pval = model_full.pvalues.iloc[-1]
            interaction_coef = model_full.params.iloc[-1]
            
            # Also test via 2-way ANOVA
            anova_table = anova_lm(model_full, typ=2)
            
            # F-statistic for interaction
            if 'C(THBS1_high):C(gene_high)' in anova_table.index:
                f_stat = anova_table.loc['C(THBS1_high):C(gene_high)', 'F']
                anova_pval = anova_table.loc['C(THBS1_high):C(gene_high)', 'PR(>F)']
            else:
                f_stat = np.nan
                anova_pval = 1.0
            
            # Effect size (proportion of variance explained by interaction)
            ss_interaction = anova_table.loc['C(THBS1_high):C(gene_high)', 'sum_sq'] if 'C(THBS1_high):C(gene_high)' in anova_table.index else 0
            ss_total = anova_table['sum_sq'].sum()
            effect_size = ss_interaction / ss_total if ss_total > 0 else 0
            
        except:
            return None
        
        return {
            'gene': gene_name,
            'n_patients': len(data),
            'surv_00_low_low': surv_00,
            'surv_01_low_high': surv_01,
            'surv_10_high_low': surv_10,
            'surv_11_high_high': surv_11,
            'additive_expected': additive_expected,
            'interaction_effect': interaction_effect,
            'interaction_pval': interaction_pval,
            'anova_pval': anova_pval,
            'f_stat': f_stat,
            'effect_size': effect_size,
            'group_00_n': len(group_00),
            'group_01_n': len(group_01),
            'group_10_n': len(group_10),
            'group_11_n': len(group_11)
        }
    
    def run_genome_scan(self):
        """
        Scan all candidate genes for epistasis with THBS1
        """
        print("\n" + "="*70)
        print("RUNNING EPISTASIS SCAN")
        print("="*70)
        
        print(f"\nTesting {len(self.candidate_genes)} genes...")
        print("This will take several minutes...")
        
        results = []
        
        for i, gene in enumerate(self.candidate_genes):
            if (i + 1) % 100 == 0:
                print(f"  Tested {i+1}/{len(self.candidate_genes)} genes...")
            
            result = self.test_epistasis(gene)
            
            if result is not None:
                results.append(result)
        
        print(f"  Tested {len(self.candidate_genes)}/{len(self.candidate_genes)} genes... DONE")
        
        self.results_df = pd.DataFrame(results)
        
        # Sort by interaction p-value
        self.results_df = self.results_df.sort_values('interaction_pval')
        
        print(f"\nCompleted epistasis scan: {len(self.results_df)} genes tested")
        
        return self.results_df
    
    def identify_top_partners(self, top_n=20):
        """
        Identify top epistatic partners
        """
        print("\n" + "="*70)
        print(f"TOP {top_n} EPISTATIC PARTNERS FOR THBS1")
        print("="*70)
        
        top_genes = self.results_df.head(top_n)
        
        print("\nRank | Gene      | P-value      | Effect | Pattern")
        print("-" * 70)
        
        for i, row in top_genes.iterrows():
            gene = row['gene']
            pval = row['interaction_pval']
            effect = row['interaction_effect']
            
            # Determine pattern
            s00 = row['surv_00_low_low']
            s11 = row['surv_11_high_high']
            
            if effect > 0:
                if s11 > s00:
                    pattern = "Synergistic (both high = BEST)"
                else:
                    pattern = "Antagonistic buffering"
            else:
                if s11 < s00:
                    pattern = "HYBRID BREAKDOWN (both high = WORST)"
                else:
                    pattern = "Compensatory"
            
            sig = "✓✓✓" if pval < 1e-10 else "✓✓" if pval < 1e-5 else "✓" if pval < 0.05 else "✗"
            
            print(f"{i+1:4d} | {gene:9s} | {pval:12.3e} | {effect:6.2f} | {pattern} {sig}")
        
        # Highlight strongest candidate
        best = top_genes.iloc[0]
        
        print("\n" + "="*70)
        print(f"STRONGEST CANDIDATE: {best['gene']}")
        print("="*70)
        print(f"Interaction P-value: {best['interaction_pval']:.3e}")
        print(f"Interaction effect: {best['interaction_effect']:.2f} months")
        print(f"Effect size: {best['effect_size']*100:.2f}% of variance")
        print(f"\nSurvival by group:")
        print(f"  Low THBS1 + Low {best['gene']:<8s}: {best['surv_00_low_low']:.2f} months (n={best['group_00_n']})")
        print(f"  Low THBS1 + High {best['gene']:<8s}: {best['surv_01_low_high']:.2f} months (n={best['group_01_n']})")
        print(f"  High THBS1 + Low {best['gene']:<8s}: {best['surv_10_high_low']:.2f} months (n={best['group_10_n']})")
        print(f"  High THBS1 + High {best['gene']:<8s}: {best['surv_11_high_high']:.2f} months (n={best['group_11_n']})")
        
        if best['interaction_effect'] < 0 and best['surv_11_high_high'] < best['surv_00_low_low']:
            print(f"\n✓✓✓ HYBRID BREAKDOWN PATTERN DETECTED!")
            print(f"Both THBS1 + {best['gene']} high → WORST survival")
            print(f"This is the THB2 to THBS1's THB1!")
        
        self.top_partners = top_genes
        
        return top_genes
    
    def test_epistasis_model_improvement(self):
        """
        Test if adding epistatic interaction improves survival prediction
        """
        print("\n" + "="*70)
        print("TESTING MODEL IMPROVEMENT WITH EPISTASIS")
        print("="*70)
        
        data = self.merged_df.copy()
        
        # Get best partner
        best_gene = self.results_df.iloc[0]['gene']
        
        data = data.dropna(subset=[best_gene])
        
        # Categorize
        best_gene_median = data[best_gene].median()
        data['gene_high'] = (data[best_gene] > best_gene_median).astype(int)
        
        # Create interaction term
        data['interaction'] = data['THBS1_high'] * data['gene_high']
        
        y = data['OS.time'].values
        
        # Model 1: THBS1 only
        X1 = data[['THBS1_high']].values
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score
        
        model1 = LinearRegression()
        model1.fit(X1, y)
        r2_1 = r2_score(y, model1.predict(X1))
        
        # Model 2: THBS1 + Gene (additive)
        X2 = data[['THBS1_high', 'gene_high']].values
        model2 = LinearRegression()
        model2.fit(X2, y)
        r2_2 = r2_score(y, model2.predict(X2))
        
        # Model 3: THBS1 + Gene + Interaction
        X3 = data[['THBS1_high', 'gene_high', 'interaction']].values
        model3 = LinearRegression()
        model3.fit(X3, y)
        r2_3 = r2_score(y, model3.predict(X3))
        
        print(f"\nBest partner gene: {best_gene}")
        print(f"\nModel 1 (THBS1 only):              R² = {r2_1*100:.4f}%")
        print(f"Model 2 (THBS1 + {best_gene}):        R² = {r2_2*100:.4f}%")
        print(f"Model 3 (THBS1 + {best_gene} + Int):  R² = {r2_3*100:.4f}%")
        
        improvement_2 = ((r2_2 - r2_1) / r2_1 * 100) if r2_1 > 0 else 0
        improvement_3 = ((r2_3 - r2_1) / r2_1 * 100) if r2_1 > 0 else 0
        
        print(f"\nImprovement from additive:   {improvement_2:.1f}%")
        print(f"Improvement from epistasis:  {improvement_3:.1f}%")
        
        if r2_3 > 0.01:  # 1%
            print(f"\n✓✓✓ EPISTASIS MODEL EXPLAINS {r2_3*100:.2f}% OF VARIANCE!")
            print(f"This is {r2_3/0.004943:.1f}× better than previous cascade model (0.49%)")
        elif r2_3 > 0.005:
            print(f"\n✓ Modest improvement with epistasis")
        else:
            print(f"\n✗ Epistasis does not substantially improve prediction")
        
        self.epistasis_models = {
            'thbs1_only': {'r2': r2_1},
            'additive': {'r2': r2_2},
            'epistasis': {'r2': r2_3}
        }
        
        return r2_1, r2_2, r2_3
    
    def visualize_epistasis(self):
        """
        Visualize epistatic interactions
        """
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)
        
        fig = plt.figure(figsize=(20, 12))
        
        # Plot 1: Manhattan plot of interaction p-values
        ax1 = fig.add_subplot(2, 3, 1)
        
        self.results_df['log10_p'] = -np.log10(self.results_df['interaction_pval'])
        
        ax1.scatter(range(len(self.results_df)), self.results_df['log10_p'],
                   alpha=0.5, s=20, c='steelblue')
        
        # Highlight top 20
        top20_indices = self.results_df.head(20).index
        top20_log10p = self.results_df.loc[top20_indices, 'log10_p']
        ax1.scatter(top20_indices, top20_log10p, c='red', s=50, alpha=0.8, label='Top 20')
        
        # Significance thresholds
        ax1.axhline(-np.log10(0.05), color='orange', linestyle='--', label='p=0.05')
        ax1.axhline(-np.log10(1e-5), color='red', linestyle='--', label='p=10⁻⁵')
        
        ax1.set_xlabel('Gene Rank', fontsize=11)
        ax1.set_ylabel('-log₁₀(P-value)', fontsize=11)
        ax1.set_title('Manhattan Plot: Epistasis P-values', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Effect size vs P-value
        ax2 = fig.add_subplot(2, 3, 2)
        
        ax2.scatter(self.results_df['effect_size']*100, 
                   self.results_df['log10_p'],
                   alpha=0.5, s=20, c='steelblue')
        
        top20 = self.results_df.head(20)
        ax2.scatter(top20['effect_size']*100, 
                   -np.log10(top20['interaction_pval']),
                   c='red', s=50, alpha=0.8)
        
        # Label top 3
        for i, row in self.results_df.head(3).iterrows():
            ax2.text(row['effect_size']*100, -np.log10(row['interaction_pval']),
                    row['gene'], fontsize=9, ha='right')
        
        ax2.set_xlabel('Effect Size (% variance explained)', fontsize=11)
        ax2.set_ylabel('-log₁₀(P-value)', fontsize=11)
        ax2.set_title('Effect Size vs Significance', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: 2×2 heatmap for best gene
        ax3 = fig.add_subplot(2, 3, 3)
        
        best = self.results_df.iloc[0]
        
        survival_matrix = np.array([
            [best['surv_00_low_low'], best['surv_01_low_high']],
            [best['surv_10_high_low'], best['surv_11_high_high']]
        ])
        
        sns.heatmap(survival_matrix, annot=True, fmt='.1f', cmap='RdYlGn',
                   xticklabels=[f'Low {best["gene"]}', f'High {best["gene"]}'],
                   yticklabels=['Low THBS1', 'High THBS1'],
                   ax=ax3, cbar_kws={'label': 'Survival (months)'})
        
        ax3.set_title(f'Epistasis Heatmap: THBS1 × {best["gene"]}\np={best["interaction_pval"]:.3e}',
                     fontsize=12)
        
        # Plot 4: Interaction effect distribution
        ax4 = fig.add_subplot(2, 3, 4)
        
        ax4.hist(self.results_df['interaction_effect'], bins=50, 
                alpha=0.7, color='purple', edgecolor='black')
        ax4.axvline(0, color='red', linestyle='--', linewidth=2, label='No interaction')
        ax4.axvline(best['interaction_effect'], color='green', linestyle='--', 
                   linewidth=2, label=f'Best: {best["gene"]}')
        
        ax4.set_xlabel('Interaction Effect (months)', fontsize=11)
        ax4.set_ylabel('Frequency', fontsize=11)
        ax4.set_title('Distribution of Interaction Effects', fontsize=12)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Plot 5: Top 20 genes barplot
        ax5 = fig.add_subplot(2, 3, 5)
        
        top20 = self.results_df.head(20)
        colors = ['red' if e < 0 else 'green' for e in top20['interaction_effect']]
        
        y_pos = range(len(top20))
        ax5.barh(y_pos, -np.log10(top20['interaction_pval']), color=colors, alpha=0.7)
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(top20['gene'], fontsize=9)
        ax5.axvline(-np.log10(0.05), color='orange', linestyle='--', alpha=0.5)
        ax5.set_xlabel('-log₁₀(P-value)', fontsize=11)
        ax5.set_title('Top 20 Epistatic Partners', fontsize=12)
        ax5.grid(True, alpha=0.3, axis='x')
        
        # Plot 6: Model comparison
        ax6 = fig.add_subplot(2, 3, 6)
        
        models = ['THBS1\nonly', 'THBS1 +\n' + best['gene'][:8], 'THBS1 +\n' + best['gene'][:8] + '\n+ Int']
        r2_values = [self.epistasis_models['thbs1_only']['r2'] * 100,
                    self.epistasis_models['additive']['r2'] * 100,
                    self.epistasis_models['epistasis']['r2'] * 100]
        
        colors_bars = ['red', 'yellow', 'green']
        bars = ax6.bar(models, r2_values, color=colors_bars, alpha=0.7, edgecolor='black')
        
        ax6.set_ylabel('R² (%)', fontsize=11)
        ax6.set_title('Model Comparison', fontsize=12)
        ax6.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for i, v in enumerate(r2_values):
            ax6.text(i, v + 0.01, f'{v:.3f}%', ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('../figures/28_epistasis_scan.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/28_epistasis_scan.png")
        plt.close()
    
    def generate_report(self):
        """Generate final report"""
        print("\n" + "="*70)
        print("FINAL REPORT: EPISTASIS ANALYSIS")
        print("="*70)
        
        best = self.results_df.iloc[0]
        
        report = f"""
GENOME-WIDE EPISTASIS SCAN FOR THBS1 PARTNER
=============================================

HYPOTHESIS:
Like rice hybrid breakdown (THB1 + THB2 → death), THBS1 requires a 
COMPLEMENTARY GENE for its effect on survival.

METHODS:
--------
- Tested {len(self.results_df)} genes for epistatic interaction with THBS1
- Used 2×2 factorial design: (THBS1 low/high) × (Gene low/high)
- Tested for non-additive interaction effects on survival

RESULTS:
========

TOP EPISTATIC PARTNER:
----------------------
Gene: {best['gene']}
Interaction P-value: {best['interaction_pval']:.3e}
Interaction effect: {best['interaction_effect']:.2f} months
Effect size: {best['effect_size']*100:.2f}% of variance

Survival by genotype combination:
  Low THBS1 + Low {best['gene']:<8s}: {best['surv_00_low_low']:.2f} months (n={best['group_00_n']})
  Low THBS1 + High {best['gene']:<8s}: {best['surv_01_low_high']:.2f} months (n={best['group_01_n']})
  High THBS1 + Low {best['gene']:<8s}: {best['surv_10_high_low']:.2f} months (n={best['group_10_n']})
  High THBS1 + High {best['gene']:<8s}: {best['surv_11_high_high']:.2f} months (n={best['group_11_n']})

"""
        
        # Determine pattern
        if best['interaction_effect'] < 0 and best['surv_11_high_high'] < best['surv_00_low_low']:
            report += f"""
PATTERN: HYBRID BREAKDOWN
-------------------------
✓✓✓ Both THBS1 HIGH + {best['gene']} HIGH → WORST survival

This matches rice hybrid breakdown pattern:
- Either gene high alone: Tolerable
- Both genes high together: LETHAL

{best['gene']} is the THB2 to THBS1's THB1!
"""
        elif best['interaction_effect'] > 0:
            report += """
PATTERN: SYNERGISTIC or BUFFERING
----------------------------------
Both genes high → Better than expected
(Positive epistasis)
"""
        
        report += f"""

MODEL PERFORMANCE:
------------------
THBS1 only:               R² = {self.epistasis_models['thbs1_only']['r2']*100:.4f}%
THBS1 + {best['gene']}:      R² = {self.epistasis_models['additive']['r2']*100:.4f}%
THBS1 + {best['gene']} + Int: R² = {self.epistasis_models['epistasis']['r2']*100:.4f}%

"""
        
        r2_epistasis = self.epistasis_models['epistasis']['r2']
        
        if r2_epistasis > 0.01:  # 1%
            improvement = r2_epistasis / 0.004943
            report += f"""
✓✓✓ BREAKTHROUGH: EPISTASIS MODEL WORKS

R² = {r2_epistasis*100:.2f}% is {improvement:.1f}× BETTER than cascade model (0.49%)

KEY FINDING:
THBS1 doesn't act alone. It requires {best['gene']} as complementary partner.
Like rice hybrid breakdown, the COMBINATION determines outcome.

BIOLOGICAL INTERPRETATION:
--------------------------
{best['gene']} may be:
1. Direct binding partner of THBS1
2. Compensatory pathway activated when THBS1 is high
3. Common upstream regulator creating genetic background
4. Downstream effector that mediates THBS1's effects

NEXT STEPS:
-----------
1. Validate THBS1-{best['gene']} interaction experimentally
2. Test in independent cohorts
3. Examine protein-protein interactions
4. Map epistatic network (does {best['gene']} interact with THBS2, VEGFA, etc?)
5. Develop 2-gene biomarker for clinical use
"""
        elif r2_epistasis > 0.005:
            report += f"""
✓ MODEST SUCCESS: Epistasis improves model moderately

Interaction is statistically significant but effect size is small.
May reflect:
1. True but weak epistasis
2. Missing third interacting gene
3. Context-dependent interaction (cancer type specific)
"""
        else:
            report += f"""
✗ EPISTASIS MODEL DOES NOT SUBSTANTIALLY IMPROVE PREDICTION

Despite significant interaction p-value, R² remains low.

Possible explanations:
1. Statistical interaction ≠ biological interaction
2. Effect size too small to be clinically relevant
3. Need to test higher-order interactions (3+ genes)
4. Angiogenesis genuinely weak predictor of survival
"""
        
        report += """

TOP 10 EPISTATIC PARTNERS:
--------------------------
"""
        
        for i, row in self.results_df.head(10).iterrows():
            report += f"{i+1:2d}. {row['gene']:<12s} p={row['interaction_pval']:.3e}, effect={row['interaction_effect']:+6.2f} months\n"
        
        report += "\n" + "="*70 + "\n"
        
        print(report)
        
        with open('../results/epistasis_scan_report.txt', 'w') as f:
            f.write(report)
        
        # Save full results
        self.results_df.to_csv('../results/epistasis_scan_full_results.csv', index=False)
        
        print("\nReport saved to: ../results/epistasis_scan_report.txt")
        print("Full results saved to: ../results/epistasis_scan_full_results.csv")
    
    def run_full_analysis(self):
        """Run complete epistasis analysis"""
        self.run_genome_scan()
        self.identify_top_partners()
        self.test_epistasis_model_improvement()
        self.visualize_epistasis()
        self.generate_report()
        
        print("\n" + "="*70)
        print("EPISTASIS SCAN COMPLETE")
        print("="*70)


if __name__ == "__main__":
    import os
    
    expression_path = '../data/TCGA_expression.tsv'
    clinical_path = '../data/TCGA_clinical.tsv'
    
    if not os.path.exists(expression_path):
        print("Expression data not found!")
        exit(1)
    
    # Scan top 1000 most variable genes (adjust if needed)
    scanner = EpistasisScanner(expression_path, clinical_path, top_n_genes=1000)
    scanner.run_full_analysis()
