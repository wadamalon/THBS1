#!/usr/bin/env python3
"""
Multi-Protein Network Analysis
Prove THBS1 acts as network coordinator/regulator
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class NetworkAnalysis:
    """
    Analyze THBS1 as network coordinator across angiogenic proteins
    """
    
    def __init__(self, expression_path, clinical_path):
        """Load expression data"""
        print("Loading TCGA expression data...")
        
        # Load full expression matrix
        self.expr_full = pd.read_csv(expression_path, sep='\t', index_col=0)
        print(f"Loaded expression matrix: {self.expr_full.shape[0]} genes × {self.expr_full.shape[1]} samples")
        
        # Define angiogenic network genes
        self.network_genes = {
            'THBS1': 'Thrombospondin-1 (coordinator)',
            'VEGFA': 'Vascular endothelial growth factor A',
            'MMP9': 'Matrix metalloproteinase 9',
            'CD36': 'THBS1 receptor',
            'CD47': 'Integrin-associated protein',
            'ITGAV': 'Integrin alpha-V',
            'ITGB1': 'Integrin beta-1',
            'THBS2': 'Thrombospondin-2 (family member)',
            'FGF2': 'Fibroblast growth factor 2',
            'PDGFB': 'Platelet-derived growth factor subunit B'
        }
        
        # Extract network genes
        available_genes = [g for g in self.network_genes.keys() if g in self.expr_full.index]
        missing_genes = [g for g in self.network_genes.keys() if g not in self.expr_full.index]
        
        print(f"\nNetwork genes found: {len(available_genes)}/{len(self.network_genes)}")
        if missing_genes:
            print(f"Missing genes: {missing_genes}")
        
        self.network_expr = self.expr_full.loc[available_genes].T
        self.network_expr.columns.name = 'Gene'
        
        print(f"Network expression matrix: {self.network_expr.shape}")
        
        # Define THBS1 critical point (from previous analysis)
        self.critical_point = 5.823
        
        # Classify samples by THBS1 regime
        self.network_expr['THBS1_regime'] = pd.cut(
            self.network_expr['THBS1'],
            bins=[0, 5.0, 7.0, np.inf],
            labels=['Subcritical', 'Critical', 'Supercritical']
        )
        
        print("\nSamples per THBS1 regime:")
        print(self.network_expr['THBS1_regime'].value_counts())
        
        # Load clinical data
        try:
            self.clinical_df = pd.read_csv(clinical_path, sep='\t')
            print(f"\nLoaded clinical data: {len(self.clinical_df)} patients")
        except:
            print("\nClinical data not loaded")
            self.clinical_df = None
        
        self.results = {}
    
    def test_variance_coupling(self):
        """
        Test 1: Does THBS1 variance predict network variance?
        If THBS1 is regulator, its fluctuations should drive network fluctuations
        """
        print("\n" + "="*60)
        print("TEST 1: VARIANCE COUPLING")
        print("Testing if THBS1 variance predicts network variance")
        print("="*60)
        
        # Calculate per-gene variance
        genes = [g for g in self.network_genes.keys() if g in self.network_expr.columns and g != 'THBS1']
        
        # Bin samples by THBS1 expression
        n_bins = 20
        thbs1_bins = pd.qcut(self.network_expr['THBS1'], n_bins, duplicates='drop')
        
        # For each bin, calculate variance of each gene
        bin_variances = {gene: [] for gene in genes}
        thbs1_variances = []
        bin_centers = []
        
        for bin_label in thbs1_bins.cat.categories:
            bin_mask = (thbs1_bins == bin_label)
            bin_data = self.network_expr[bin_mask]
            
            if len(bin_data) > 5:
                # THBS1 variance in this bin
                thbs1_var = bin_data['THBS1'].var()
                thbs1_variances.append(thbs1_var)
                bin_centers.append(bin_data['THBS1'].mean())
                
                # Network gene variances
                for gene in genes:
                    if gene in bin_data.columns:
                        bin_variances[gene].append(bin_data[gene].var())
        
        # Test correlation between THBS1 variance and each gene's variance
        print("\nCorrelation between THBS1 variance and network gene variances:")
        print(f"{'Gene':<15} {'Correlation':<12} {'P-value':<12} {'Interpretation'}")
        print("-" * 60)
        
        coupling_results = []
        
        for gene in genes:
            if len(bin_variances[gene]) > 0:
                r, p = stats.pearsonr(thbs1_variances, bin_variances[gene])
                sig = "✓ Coupled" if p < 0.05 and r > 0.3 else ""
                
                print(f"{gene:<15} {r:>6.3f}       {p:>10.3e}  {sig}")
                
                coupling_results.append({
                    'Gene': gene,
                    'Correlation': r,
                    'P-value': p,
                    'Coupled': p < 0.05 and r > 0.3
                })
        
        coupling_df = pd.DataFrame(coupling_results)
        n_coupled = coupling_df['Coupled'].sum()
        
        print(f"\n{n_coupled}/{len(genes)} genes show variance coupling with THBS1")
        
        if n_coupled >= len(genes) * 0.5:
            print("✓ THBS1 acts as VARIANCE REGULATOR (>50% genes coupled)")
        else:
            print("✗ Weak variance coupling")
        
        self.results['variance_coupling'] = coupling_df
        
        # Visualize
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, gene in enumerate(genes[:6]):
            if gene in bin_variances and len(bin_variances[gene]) > 0:
                ax = axes[i]
                ax.scatter(thbs1_variances, bin_variances[gene], alpha=0.6, s=50)
                
                # Fit line
                z = np.polyfit(thbs1_variances, bin_variances[gene], 1)
                p = np.poly1d(z)
                x_line = np.linspace(min(thbs1_variances), max(thbs1_variances), 100)
                ax.plot(x_line, p(x_line), 'r--', linewidth=2)
                
                r = coupling_df[coupling_df['Gene'] == gene]['Correlation'].values[0]
                pval = coupling_df[coupling_df['Gene'] == gene]['P-value'].values[0]
                
                ax.set_xlabel('THBS1 Variance', fontsize=10)
                ax.set_ylabel(f'{gene} Variance', fontsize=10)
                ax.set_title(f'{gene}\nr={r:.3f}, p={pval:.3e}', fontsize=11)
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/07_variance_coupling.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/07_variance_coupling.png")
        plt.close()
        
        return coupling_df
    
    def test_network_integration(self):
        """
        Test 2: Does critical THBS1 regime show maximal network integration?
        Measure: Average pairwise correlation between network genes
        """
        print("\n" + "="*60)
        print("TEST 2: NETWORK INTEGRATION AT CRITICAL POINT")
        print("Testing if critical THBS1 maximizes network coordination")
        print("="*60)
        
        genes = [g for g in self.network_genes.keys() if g in self.network_expr.columns and g != 'THBS1']
        
        # Calculate average pairwise correlation in each regime
        regime_correlations = {}
        
        for regime in ['Subcritical', 'Critical', 'Supercritical']:
            regime_data = self.network_expr[self.network_expr['THBS1_regime'] == regime][genes]
            
            if len(regime_data) > 10:
                # Calculate correlation matrix
                corr_matrix = regime_data.corr()
                
                # Get upper triangle (avoid double-counting)
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                correlations = corr_matrix.where(mask).stack().values
                
                # Remove NaN
                correlations = correlations[~np.isnan(correlations)]
                
                regime_correlations[regime] = {
                    'mean': np.mean(np.abs(correlations)),
                    'median': np.median(np.abs(correlations)),
                    'std': np.std(correlations),
                    'n_samples': len(regime_data),
                    'correlations': correlations
                }
                
                print(f"\n{regime} regime (n={len(regime_data)}):")
                print(f"  Mean |correlation|: {regime_correlations[regime]['mean']:.3f}")
                print(f"  Median |correlation|: {regime_correlations[regime]['median']:.3f}")
                print(f"  Std correlation: {regime_correlations[regime]['std']:.3f}")
        
        # Test if critical regime has highest integration
        critical_integration = regime_correlations['Critical']['mean']
        subcritical_integration = regime_correlations['Subcritical']['mean']
        supercritical_integration = regime_correlations['Supercritical']['mean']
        
        print(f"\n{'='*60}")
        if (critical_integration > subcritical_integration and 
            critical_integration > supercritical_integration):
            print("✓ CRITICAL REGIME shows MAXIMAL NETWORK INTEGRATION")
            print("  This supports THBS1 as network coordinator")
        else:
            print("✗ Critical regime does not show maximal integration")
        
        self.results['network_integration'] = regime_correlations
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Bar plot of mean correlation
        regimes = ['Subcritical', 'Critical', 'Supercritical']
        means = [regime_correlations[r]['mean'] for r in regimes]
        colors_map = {'Subcritical': 'blue', 'Critical': 'green', 'Supercritical': 'red'}
        colors = [colors_map[r] for r in regimes]
        
        ax1.bar(regimes, means, color=colors, alpha=0.6, edgecolor='black')
        ax1.set_ylabel('Mean |Correlation|', fontsize=12)
        ax1.set_title('Network Integration by THBS1 Regime', fontsize=14)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Distribution of correlations
        for regime in regimes:
            corrs = regime_correlations[regime]['correlations']
            ax2.hist(corrs, bins=30, alpha=0.5, label=regime, color=colors_map[regime])
        
        ax2.set_xlabel('Pairwise Correlation', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Distribution of Network Correlations', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/08_network_integration.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/08_network_integration.png")
        plt.close()
        
        return regime_correlations
    
    def test_network_criticality_survival(self):
        """
        Test 3: Does network criticality predict survival better than THBS1 alone?
        Network criticality = number of proteins near their critical points
        """
        print("\n" + "="*60)
        print("TEST 3: NETWORK CRITICALITY PREDICTS SURVIVAL")
        print("Testing if multi-protein criticality outperforms single-protein")
        print("="*60)
        
        if self.clinical_df is None:
            print("Clinical data not available, skipping survival analysis")
            return None
        
        genes = [g for g in self.network_genes.keys() if g in self.network_expr.columns]
        
        # Find critical point for each gene (peak variance)
        gene_critical_points = {}
        
        print("\nFinding critical points for each gene:")
        for gene in genes:
            expr = self.network_expr[gene].dropna()
            
            # Bin and find peak variance
            n_bins = 20
            bins = pd.qcut(expr, n_bins, duplicates='drop')
            
            variances = []
            centers = []
            
            for bin_label in bins.cat.categories:
                bin_mask = (bins == bin_label)
                bin_data = expr[bin_mask]
                if len(bin_data) > 5:
                    variances.append(bin_data.var())
                    centers.append(bin_data.mean())
            
            if len(variances) > 0:
                peak_idx = np.argmax(variances)
                critical_val = centers[peak_idx]
                gene_critical_points[gene] = critical_val
                print(f"  {gene}: Fc = {critical_val:.3f}")
        
        # Calculate network criticality score for each sample
        # Score = fraction of genes within ±1.0 of their critical point
        
        criticality_scores = []
        sample_ids = []
        
        for idx, row in self.network_expr.iterrows():
            n_critical = 0
            n_total = 0
            
            for gene in genes:
                if gene in gene_critical_points and not pd.isna(row[gene]):
                    fc = gene_critical_points[gene]
                    if abs(row[gene] - fc) <= 1.0:  # Within ±1.0 of critical point
                        n_critical += 1
                    n_total += 1
            
            if n_total > 0:
                score = n_critical / n_total
                criticality_scores.append(score)
                sample_ids.append(idx)
        
        # Create dataframe
        criticality_df = pd.DataFrame({
            'sample_id': sample_ids,
            'network_criticality_score': criticality_scores,
            'THBS1': self.network_expr.loc[sample_ids, 'THBS1']
        })
        
        print(f"\nCalculated network criticality for {len(criticality_df)} samples")
        print(f"Mean criticality score: {criticality_df['network_criticality_score'].mean():.3f}")
        print(f"Score range: {criticality_df['network_criticality_score'].min():.3f} - {criticality_df['network_criticality_score'].max():.3f}")
        
        # Merge with clinical data
        # Standardize sample IDs
        def standardize_id(sid):
            if isinstance(sid, str) and sid.startswith('TCGA'):
                parts = sid.split('-')
                if len(parts) >= 3:
                    return '-'.join(parts[:3])
            return sid
        
        criticality_df['sample_id_std'] = criticality_df['sample_id'].apply(standardize_id)
        
        if 'sample' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['sample'].apply(standardize_id)
        elif '_PATIENT' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['_PATIENT'].apply(standardize_id)
        
        # Convert survival time to months
        if 'OS.time' in self.clinical_df.columns:
            self.clinical_df['OS.time'] = self.clinical_df['OS.time'] / 30.44
        
        # Merge
        merged = pd.merge(criticality_df, self.clinical_df, on='sample_id_std', how='inner')
        print(f"Merged with clinical data: {len(merged)} patients")
        
        if len(merged) < 100:
            print("Not enough samples for survival analysis")
            return None
        
        # Test: Network criticality vs survival
        merged_clean = merged.dropna(subset=['network_criticality_score', 'THBS1', 'OS.time', 'OS'])
        
        # Split by network criticality
        high_crit = merged_clean[merged_clean['network_criticality_score'] > merged_clean['network_criticality_score'].median()]
        low_crit = merged_clean[merged_clean['network_criticality_score'] <= merged_clean['network_criticality_score'].median()]
        
        print(f"\nHigh network criticality (n={len(high_crit)}):")
        print(f"  Median survival: {high_crit['OS.time'].median():.1f} months")
        print(f"  Death rate: {high_crit['OS'].mean():.1%}")
        
        print(f"\nLow network criticality (n={len(low_crit)}):")
        print(f"  Median survival: {low_crit['OS.time'].median():.1f} months")
        print(f"  Death rate: {low_crit['OS'].mean():.1%}")
        
        # T-test
        t_stat, p_network = stats.ttest_ind(high_crit['OS.time'], low_crit['OS.time'])
        
        print(f"\nT-test (network criticality):")
        print(f"  P-value: {p_network:.3e}")
        
        # Compare to THBS1 alone
        thbs1_median = merged_clean['THBS1'].median()
        high_thbs1 = merged_clean[merged_clean['THBS1'] > thbs1_median]
        low_thbs1 = merged_clean[merged_clean['THBS1'] <= thbs1_median]
        
        t_stat_thbs1, p_thbs1 = stats.ttest_ind(high_thbs1['OS.time'], low_thbs1['OS.time'])
        
        print(f"\nT-test (THBS1 alone):")
        print(f"  P-value: {p_thbs1:.3e}")
        
        print(f"\n{'='*60}")
        if p_network < p_thbs1 and p_network < 0.05:
            print("✓ NETWORK CRITICALITY predicts survival BETTER than THBS1 alone")
            print("  This validates the multi-protein network hypothesis")
        elif p_network < 0.05:
            print("✓ Network criticality predicts survival (but not better than THBS1)")
        else:
            print("✗ Network criticality does not predict survival")
        
        self.results['survival_analysis'] = {
            'p_network': p_network,
            'p_thbs1': p_thbs1,
            'high_crit_survival': high_crit['OS.time'].median(),
            'low_crit_survival': low_crit['OS.time'].median()
        }
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Survival by network criticality
        ax1.boxplot([low_crit['OS.time'], high_crit['OS.time']], 
                    labels=['Low Criticality', 'High Criticality'],
                    patch_artist=True)
        ax1.set_ylabel('Survival Time (months)', fontsize=12)
        ax1.set_title(f'Survival by Network Criticality\np={p_network:.3e}', fontsize=14)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Scatter: criticality score vs survival
        ax2.scatter(merged_clean['network_criticality_score'], merged_clean['OS.time'], 
                   alpha=0.3, s=20)
        ax2.set_xlabel('Network Criticality Score', fontsize=12)
        ax2.set_ylabel('Survival Time (months)', fontsize=12)
        ax2.set_title('Survival vs Network Criticality', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/09_network_criticality_survival.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/09_network_criticality_survival.png")
        plt.close()
        
        return merged_clean
    
    def generate_report(self):
        """Generate comprehensive report"""
        print("\n" + "="*60)
        print("NETWORK ANALYSIS SUMMARY")
        print("="*60)
        
        report = f"""
THBS1 as Network Coordinator - Analysis Report
===============================================

RESEARCH QUESTION:
Does THBS1 act as a regulator/coordinator of the angiogenic network?

TEST 1: VARIANCE COUPLING
--------------------------
{len(self.results['variance_coupling'])} genes analyzed
{self.results['variance_coupling']['Coupled'].sum()} genes show variance coupling with THBS1
Interpretation: {"✓ THBS1 regulates network variance" if self.results['variance_coupling']['Coupled'].sum() >= len(self.results['variance_coupling']) * 0.5 else "✗ Weak variance regulation"}

Coupled genes:
{self.results['variance_coupling'][self.results['variance_coupling']['Coupled']][['Gene', 'Correlation', 'P-value']].to_string(index=False)}

TEST 2: NETWORK INTEGRATION
----------------------------
"""
        
        for regime in ['Subcritical', 'Critical', 'Supercritical']:
            if regime in self.results['network_integration']:
                integration = self.results['network_integration'][regime]
                report += f"{regime}: Mean |correlation| = {integration['mean']:.3f}\n"
        
        critical_int = self.results['network_integration']['Critical']['mean']
        sub_int = self.results['network_integration']['Subcritical']['mean']
        super_int = self.results['network_integration']['Supercritical']['mean']
        
        report += f"\nInterpretation: "
        if critical_int > sub_int and critical_int > super_int:
            report += "✓ Critical THBS1 maximizes network integration\n"
        else:
            report += "✗ Critical regime does not show maximal integration\n"
        
        if 'survival_analysis' in self.results and self.results['survival_analysis'] is not None:
            surv = self.results['survival_analysis']
            report += f"""
TEST 3: NETWORK CRITICALITY & SURVIVAL
---------------------------------------
Network criticality p-value: {surv['p_network']:.3e}
THBS1 alone p-value: {surv['p_thbs1']:.3e}

High network criticality: {surv['high_crit_survival']:.1f} months median survival
Low network criticality: {surv['low_crit_survival']:.1f} months median survival

Interpretation: {"✓ Network criticality predicts survival better than THBS1 alone" if surv['p_network'] < surv['p_thbs1'] and surv['p_network'] < 0.05 else "✗ Network criticality does not improve prediction"}
"""
        
        report += """
CONCLUSIONS:
------------
"""
        
        n_tests_passed = 0
        
        if self.results['variance_coupling']['Coupled'].sum() >= len(self.results['variance_coupling']) * 0.5:
            n_tests_passed += 1
            report += "✓ THBS1 regulates network variance (Test 1 passed)\n"
        
        if critical_int > sub_int and critical_int > super_int:
            n_tests_passed += 1
            report += "✓ Critical THBS1 maximizes coordination (Test 2 passed)\n"
        
        if 'survival_analysis' in self.results and self.results['survival_analysis'] is not None:
            surv = self.results['survival_analysis']
            if surv['p_network'] < 0.05:
                n_tests_passed += 1
                report += "✓ Network criticality predicts outcomes (Test 3 passed)\n"
        
        report += f"\nOVERALL: {n_tests_passed}/3 tests support THBS1 as network coordinator\n"
        
        if n_tests_passed >= 2:
            report += "\n✓✓ STRONG EVIDENCE that THBS1 acts as network regulator/coordinator\n"
        elif n_tests_passed == 1:
            report += "\n~ MODERATE EVIDENCE for network coordination role\n"
        else:
            report += "\n✗ WEAK EVIDENCE for network coordination\n"
        
        print(report)
        
        with open('../results/network_analysis_report.txt', 'w') as f:
            f.write(report)
        
        print("\nReport saved to: ../results/network_analysis_report.txt")
    
    def run_full_analysis(self):
        """Run all network analyses"""
        print("\n" + "="*60)
        print("THBS1 NETWORK COORDINATOR ANALYSIS")
        print("="*60)
        
        self.test_variance_coupling()
        self.test_network_integration()
        self.test_network_criticality_survival()
        self.generate_report()
        
        print("\n" + "="*60)
        print("NETWORK ANALYSIS COMPLETE")
        print("="*60)


if __name__ == "__main__":
    import os
    
    expression_path = '../data/TCGA_expression.tsv'
    clinical_path = '../data/TCGA_clinical.tsv'
    
    if not os.path.exists(expression_path):
        print("Expression data not found!")
        exit(1)
    
    analyzer = NetworkAnalysis(expression_path, clinical_path)
    analyzer.run_full_analysis()
