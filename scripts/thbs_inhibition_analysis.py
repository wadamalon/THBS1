#!/usr/bin/env python3
"""
THBS Family Inhibition Analysis
Test if THBS family acts as anti-angiogenic brake predicting survival
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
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

class THBSInhibitionAnalysis:
    """
    Test THBS family as anti-angiogenic brake system
    """
    
    def __init__(self, expression_path, clinical_path):
        """Load data"""
        print("Loading TCGA expression data...")
        
        # Load full expression matrix
        self.expr_full = pd.read_csv(expression_path, sep='\t', index_col=0)
        
        # Extract THBS family
        thbs_genes = ['THBS1', 'THBS2', 'THBS3', 'THBS4']
        available_thbs = [g for g in thbs_genes if g in self.expr_full.index]
        
        print(f"Found THBS family members: {available_thbs}")
        
        self.thbs_expr = self.expr_full.loc[available_thbs].T
        
        # Also get pro-angiogenic genes
        proangio_genes = ['VEGFA', 'FGF2', 'MMP9', 'PDGFB']
        available_proangio = [g for g in proangio_genes if g in self.expr_full.index]
        
        self.proangio_expr = self.expr_full.loc[available_proangio].T
        
        print(f"Found pro-angiogenic genes: {available_proangio}")
        print(f"Total samples: {len(self.thbs_expr)}")
        
        # Load clinical
        self.clinical_df = pd.read_csv(clinical_path, sep='\t')
        
        # Standardize IDs
        self.thbs_expr['sample_id_std'] = self.thbs_expr.index.map(standardize_sample_id)
        
        if 'sample' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['sample'].apply(standardize_sample_id)
        elif '_PATIENT' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['_PATIENT'].apply(standardize_sample_id)
        
        # Convert survival to months
        if 'OS.time' in self.clinical_df.columns:
            self.clinical_df['OS.time'] = self.clinical_df['OS.time'] / 30.44
        
        self.results = {}
    
    def calculate_inhibition_scores(self):
        """Calculate THBS family inhibition score"""
        print("\n" + "="*60)
        print("CALCULATING THBS INHIBITION SCORES")
        print("="*60)
        
        # Method 1: Simple sum
        if 'THBS1' in self.thbs_expr.columns and 'THBS2' in self.thbs_expr.columns:
            self.thbs_expr['THBS_sum'] = self.thbs_expr['THBS1'] + self.thbs_expr['THBS2']
            
            # Method 2: Weighted by variance coupling
            # THBS2 had r=0.89 coupling, THBS1 is reference
            self.thbs_expr['THBS_weighted'] = (0.5 * self.thbs_expr['THBS1'] + 
                                                0.89 * self.thbs_expr['THBS2'])
            
            print("Created inhibition scores:")
            print(f"  THBS_sum = THBS1 + THBS2")
            print(f"  THBS_weighted = 0.5*THBS1 + 0.89*THBS2")
            
            print(f"\nTHBS_sum range: {self.thbs_expr['THBS_sum'].min():.2f} - {self.thbs_expr['THBS_sum'].max():.2f}")
            print(f"THBS_weighted range: {self.thbs_expr['THBS_weighted'].min():.2f} - {self.thbs_expr['THBS_weighted'].max():.2f}")
    
    def test_thbs_proangio_relationship(self):
        """Test if high THBS suppresses pro-angiogenic network"""
        print("\n" + "="*60)
        print("TEST: THBS INHIBITS PRO-ANGIOGENIC NETWORK")
        print("="*60)
        
        # Merge THBS and pro-angiogenic expression
        combined = self.thbs_expr.copy()
        for col in self.proangio_expr.columns:
            if col not in combined.columns:
                combined[col] = self.proangio_expr[col]
        
        # Split by THBS inhibition level
        median_thbs = combined['THBS_sum'].median()
        
        high_thbs = combined[combined['THBS_sum'] > median_thbs]
        low_thbs = combined[combined['THBS_sum'] <= median_thbs]
        
        print(f"\nHigh THBS inhibition (n={len(high_thbs)}):")
        print(f"  Mean THBS_sum: {high_thbs['THBS_sum'].mean():.2f}")
        
        print(f"\nLow THBS inhibition (n={len(low_thbs)}):")
        print(f"  Mean THBS_sum: {low_thbs['THBS_sum'].mean():.2f}")
        
        # Test if pro-angiogenic genes are suppressed when THBS is high
        print("\n" + "-"*60)
        print("Pro-angiogenic gene expression:")
        print(f"{'Gene':<10} {'High THBS':<12} {'Low THBS':<12} {'P-value':<12} {'Effect'}")
        print("-"*60)
        
        suppression_results = []
        
        for gene in ['VEGFA', 'FGF2', 'MMP9', 'PDGFB']:
            if gene in combined.columns:
                high_expr = high_thbs[gene].mean()
                low_expr = low_thbs[gene].mean()
                
                t_stat, p_val = stats.ttest_ind(high_thbs[gene].dropna(), 
                                                 low_thbs[gene].dropna())
                
                suppressed = "✓ Suppressed" if (high_expr < low_expr and p_val < 0.05) else ""
                
                print(f"{gene:<10} {high_expr:>8.3f}     {low_expr:>8.3f}     {p_val:>10.3e}  {suppressed}")
                
                suppression_results.append({
                    'Gene': gene,
                    'High_THBS': high_expr,
                    'Low_THBS': low_expr,
                    'P_value': p_val,
                    'Suppressed': high_expr < low_expr and p_val < 0.05
                })
        
        n_suppressed = sum([r['Suppressed'] for r in suppression_results])
        
        print(f"\n{n_suppressed}/4 pro-angiogenic genes suppressed by high THBS")
        
        if n_suppressed >= 2:
            print("✓ THBS family acts as anti-angiogenic BRAKE")
        else:
            print("✗ No clear suppression pattern")
        
        self.results['suppression'] = suppression_results
        
        return combined
    
    def test_thbs_survival(self):
        """Test if high THBS inhibition improves survival"""
        print("\n" + "="*60)
        print("TEST: THBS INHIBITION PREDICTS SURVIVAL")
        print("="*60)
        
        # Merge with clinical
        merged = pd.merge(self.thbs_expr, self.clinical_df, 
                         on='sample_id_std', how='inner')
        
        print(f"Merged {len(merged)} patients with survival data")
        
        merged_clean = merged.dropna(subset=['THBS_sum', 'THBS_weighted', 'OS.time', 'OS'])
        
        print(f"Clean dataset: {len(merged_clean)} patients")
        
        # Test both scoring methods
        for score_name in ['THBS_sum', 'THBS_weighted']:
            print(f"\n--- Using {score_name} ---")
            
            # Split by median
            median_score = merged_clean[score_name].median()
            high_inhibition = merged_clean[merged_clean[score_name] > median_score]
            low_inhibition = merged_clean[merged_clean[score_name] <= median_score]
            
            print(f"\nHigh THBS inhibition (n={len(high_inhibition)}):")
            print(f"  Median survival: {high_inhibition['OS.time'].median():.1f} months")
            print(f"  Death rate: {high_inhibition['OS'].mean():.1%}")
            
            print(f"\nLow THBS inhibition (n={len(low_inhibition)}):")
            print(f"  Median survival: {low_inhibition['OS.time'].median():.1f} months")
            print(f"  Death rate: {low_inhibition['OS'].mean():.1%}")
            
            # T-test
            t_stat, p_val = stats.ttest_ind(high_inhibition['OS.time'], 
                                            low_inhibition['OS.time'])
            
            improvement = ((high_inhibition['OS.time'].median() - 
                           low_inhibition['OS.time'].median()) / 
                          low_inhibition['OS.time'].median()) * 100
            
            print(f"\nT-test: p = {p_val:.3e}")
            print(f"Survival improvement: {improvement:+.1f}%")
            
            if p_val < 0.05 and improvement > 0:
                print("✓ High THBS inhibition → BETTER survival")
            elif p_val < 0.05 and improvement < 0:
                print("✗ High THBS inhibition → WORSE survival (unexpected!)")
            else:
                print("✗ No significant survival difference")
            
            self.results[f'{score_name}_survival'] = {
                'p_value': p_val,
                'improvement': improvement,
                'high_survival': high_inhibition['OS.time'].median(),
                'low_survival': low_inhibition['OS.time'].median()
            }
        
        # Visualize
        self.plot_survival_by_thbs(merged_clean)
        
        return merged_clean
    
    def test_quartile_analysis(self):
        """Test survival across THBS quartiles"""
        print("\n" + "="*60)
        print("QUARTILE ANALYSIS")
        print("="*60)
        
        # Merge with clinical
        merged = pd.merge(self.thbs_expr, self.clinical_df, 
                         on='sample_id_std', how='inner')
        
        merged_clean = merged.dropna(subset=['THBS_sum', 'OS.time', 'OS'])
        
        # Create quartiles
        merged_clean['THBS_quartile'] = pd.qcut(merged_clean['THBS_sum'], 
                                                  q=4, 
                                                  labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)'])
        
        print("\nSurvival by THBS inhibition quartile:")
        print(f"{'Quartile':<15} {'N':<8} {'Median Survival':<18} {'Death Rate'}")
        print("-"*60)
        
        quartile_stats = []
        
        for q in ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']:
            q_data = merged_clean[merged_clean['THBS_quartile'] == q]
            
            median_surv = q_data['OS.time'].median()
            death_rate = q_data['OS'].mean()
            
            print(f"{q:<15} {len(q_data):<8} {median_surv:>8.1f} months     {death_rate:>6.1%}")
            
            quartile_stats.append({
                'Quartile': q,
                'N': len(q_data),
                'Median_Survival': median_surv,
                'Death_Rate': death_rate
            })
        
        # ANOVA across quartiles
        groups = [merged_clean[merged_clean['THBS_quartile'] == q]['OS.time'].dropna() 
                  for q in ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']]
        
        f_stat, p_anova = stats.f_oneway(*groups)
        
        print(f"\nANOVA across quartiles: F={f_stat:.3f}, p={p_anova:.3e}")
        
        if p_anova < 0.05:
            print("✓ Significant survival difference across THBS levels")
        else:
            print("✗ No significant difference")
        
        self.results['quartile_anova'] = p_anova
        self.results['quartile_stats'] = pd.DataFrame(quartile_stats)
        
        # Plot
        self.plot_quartile_survival(merged_clean)
    
    def plot_survival_by_thbs(self, data):
        """Plot survival curves by THBS inhibition"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        for idx, score_name in enumerate(['THBS_sum', 'THBS_weighted']):
            ax = axes[idx]
            
            median_score = data[score_name].median()
            high_thbs = data[data[score_name] > median_score].sort_values('OS.time')
            low_thbs = data[data[score_name] <= median_score].sort_values('OS.time')
            
            # Kaplan-Meier curves
            for group_data, label, color in [(high_thbs, 'High THBS', 'green'),
                                              (low_thbs, 'Low THBS', 'red')]:
                times = group_data['OS.time'].values
                events = group_data['OS'].values
                
                survival_prob = []
                time_points = []
                n_events = 0
                
                for i, (t, e) in enumerate(zip(times, events)):
                    if e == 1:
                        n_events += 1
                    survival_prob.append(1 - (n_events / len(times)))
                    time_points.append(t)
                
                ax.step(time_points, survival_prob, where='post',
                       label=f'{label} (n={len(group_data)})',
                       color=color, linewidth=2)
            
            p_val = self.results[f'{score_name}_survival']['p_value']
            
            ax.set_xlabel('Time (months)', fontsize=12)
            ax.set_ylabel('Survival Probability', fontsize=12)
            ax.set_title(f'Survival by {score_name}\np={p_val:.3e}', fontsize=13)
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        plt.savefig('../figures/10_thbs_inhibition_survival.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/10_thbs_inhibition_survival.png")
        plt.close()
    
    def plot_quartile_survival(self, data):
        """Plot survival by THBS quartiles"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Kaplan-Meier by quartile
        colors = {'Q1 (Lowest)': 'red', 'Q2': 'orange', 
                  'Q3': 'lightgreen', 'Q4 (Highest)': 'darkgreen'}
        
        for q in ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']:
            q_data = data[data['THBS_quartile'] == q].sort_values('OS.time')
            
            if len(q_data) > 0:
                times = q_data['OS.time'].values
                events = q_data['OS'].values
                
                survival_prob = []
                time_points = []
                n_events = 0
                
                for i, (t, e) in enumerate(zip(times, events)):
                    if e == 1:
                        n_events += 1
                    survival_prob.append(1 - (n_events / len(times)))
                    time_points.append(t)
                
                ax1.step(time_points, survival_prob, where='post',
                        label=f'{q} (n={len(q_data)})',
                        color=colors[q], linewidth=2)
        
        ax1.set_xlabel('Time (months)', fontsize=12)
        ax1.set_ylabel('Survival Probability', fontsize=12)
        ax1.set_title(f'Survival by THBS Quartile\nANOVA p={self.results["quartile_anova"]:.3e}', 
                     fontsize=13)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1.05])
        
        # Box plot
        quartile_order = ['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)']
        quartile_data_list = [data[data['THBS_quartile'] == q]['OS.time'].values 
                             for q in quartile_order]
        
        bp = ax2.boxplot(quartile_data_list, labels=['Q1', 'Q2', 'Q3', 'Q4'],
                        patch_artist=True)
        
        for patch, q in zip(bp['boxes'], quartile_order):
            patch.set_facecolor(colors[q])
            patch.set_alpha(0.6)
        
        ax2.set_xlabel('THBS Inhibition Quartile', fontsize=12)
        ax2.set_ylabel('Survival Time (months)', fontsize=12)
        ax2.set_title('Survival Distribution by Quartile', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('../figures/11_thbs_quartile_survival.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/11_thbs_quartile_survival.png")
        plt.close()
    
    def generate_report(self):
        """Generate final report"""
        print("\n" + "="*60)
        print("THBS INHIBITION ANALYSIS - SUMMARY")
        print("="*60)
        
        report = f"""
THBS Family as Anti-Angiogenic Brake - Analysis Report
=======================================================

HYPOTHESIS:
THBS family (THBS1 + THBS2) acts as anti-angiogenic brake.
High THBS → vessels inhibited → better survival

KEY FINDINGS:
-------------

1. PRO-ANGIOGENIC SUPPRESSION:
"""
        
        if 'suppression' in self.results:
            n_suppressed = sum([r['Suppressed'] for r in self.results['suppression']])
            report += f"   {n_suppressed}/4 pro-angiogenic genes suppressed by high THBS\n"
            for r in self.results['suppression']:
                if r['Suppressed']:
                    report += f"   ✓ {r['Gene']}: p={r['P_value']:.3e}\n"
        
        report += "\n2. SURVIVAL PREDICTION:\n"
        
        for score in ['THBS_sum', 'THBS_weighted']:
            if f'{score}_survival' in self.results:
                surv = self.results[f'{score}_survival']
                report += f"\n   {score}:\n"
                report += f"     High THBS: {surv['high_survival']:.1f} months\n"
                report += f"     Low THBS: {surv['low_survival']:.1f} months\n"
                report += f"     Improvement: {surv['improvement']:+.1f}%\n"
                report += f"     P-value: {surv['p_value']:.3e}\n"
                
                if surv['p_value'] < 0.05 and surv['improvement'] > 0:
                    report += "     ✓ High THBS inhibition → BETTER survival\n"
                elif surv['p_value'] < 0.05 and surv['improvement'] < 0:
                    report += "     ✗ High THBS inhibition → WORSE survival\n"
                else:
                    report += "     ✗ No significant effect\n"
        
        if 'quartile_anova' in self.results:
            report += f"\n3. QUARTILE ANALYSIS:\n"
            report += f"   ANOVA p-value: {self.results['quartile_anova']:.3e}\n"
            
            if self.results['quartile_anova'] < 0.05:
                report += "   ✓ Significant survival trend across THBS levels\n"
            else:
                report += "   ✗ No significant trend\n"
            
            report += "\n   Survival by quartile:\n"
            for _, row in self.results['quartile_stats'].iterrows():
                report += f"   {row['Quartile']}: {row['Median_Survival']:.1f} months\n"
        
        report += """
CONCLUSIONS:
------------
"""
        
        # Count evidence
        evidence_count = 0
        
        if 'suppression' in self.results:
            n_suppressed = sum([r['Suppressed'] for r in self.results['suppression']])
            if n_suppressed >= 2:
                evidence_count += 1
                report += "✓ THBS suppresses pro-angiogenic network\n"
        
        for score in ['THBS_sum', 'THBS_weighted']:
            if f'{score}_survival' in self.results:
                surv = self.results[f'{score}_survival']
                if surv['p_value'] < 0.05 and surv['improvement'] > 0:
                    evidence_count += 1
                    report += f"✓ {score} predicts survival\n"
                    break
        
        if evidence_count >= 2:
            report += "\n✓✓ STRONG EVIDENCE: THBS family acts as anti-angiogenic brake\n"
        elif evidence_count == 1:
            report += "\n~ MODERATE EVIDENCE for anti-angiogenic brake hypothesis\n"
        else:
            report += "\n✗ WEAK EVIDENCE for brake hypothesis\n"
        
        print(report)
        
        with open('../results/thbs_inhibition_report.txt', 'w') as f:
            f.write(report)
        
        print("\nReport saved to: ../results/thbs_inhibition_report.txt")
    
    def run_full_analysis(self):
        """Run all analyses"""
        print("\n" + "="*60)
        print("THBS FAMILY INHIBITION ANALYSIS")
        print("="*60)
        
        self.calculate_inhibition_scores()
        self.test_thbs_proangio_relationship()
        self.test_thbs_survival()
        self.test_quartile_analysis()
        self.generate_report()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)


if __name__ == "__main__":
    import os
    
    expression_path = '../data/TCGA_expression.tsv'
    clinical_path = '../data/TCGA_clinical.tsv'
    
    if not os.path.exists(expression_path):
        print("Expression data not found!")
        exit(1)
    
    analyzer = THBSInhibitionAnalysis(expression_path, clinical_path)
    analyzer.run_full_analysis()
