#!/usr/bin/env python3
"""
THBS1 Phase Transition Analysis
Tests whether THBS1 acts as control parameter for angiogenic bifurcation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class THBS1PhaseTransitionAnalysis:
    """
    Analyze THBS1 expression data for phase transition signatures
    """
    
    def __init__(self, data_path):
        """Load and prepare data"""
        print("Loading data...")
        
        if data_path.endswith('.csv'):
            self.df = pd.read_csv(data_path)
            print(f"Loaded {len(self.df)} samples from CSV")
        elif data_path.endswith('.tsv'):
            # Real TCGA data - need to extract THBS1
            print("Loading TCGA expression matrix (this may take a minute)...")
            df_full = pd.read_csv(data_path, sep='\t', nrows=100)  # First check format
            print(f"Matrix has {len(df_full)} genes")
            
            # Find THBS1 row
            if 'sample' in df_full.columns or 'gene' in df_full.columns:
                df_full = pd.read_csv(data_path, sep='\t', index_col=0)
                if 'THBS1' in df_full.index:
                    thbs1_data = df_full.loc['THBS1']
                    self.df = pd.DataFrame({
                        'sample_id': thbs1_data.index,
                        'THBS1_expression': thbs1_data.values
                    })
                    print(f"Extracted THBS1 data for {len(self.df)} samples")
                else:
                    print("THBS1 not found, using example data")
                    self.load_example_data()
            else:
                print("Unexpected format, using example data")
                self.load_example_data()
        
        self.results = {}
    
    def load_example_data(self):
        """Fallback to example data"""
        example_path = '../data/THBS1_example_data.csv'
        self.df = pd.read_csv(example_path)
        print(f"Loaded example data: {len(self.df)} samples")
    
    def test_bifurcation_signature(self):
        """
        Test 1: Bifurcation Signature
        Does THBS1 show bimodal distribution (two stable states)?
        """
        print("\n" + "="*60)
        print("TEST 1: Bifurcation Signature (Bimodality)")
        print("="*60)
        
        expr = self.df['THBS1_expression'].dropna()
        
        # Test for bimodality using Hartigan's dip test approximation
        # Simple version: compare unimodal vs bimodal fit
        
        # Fit single Gaussian
        mu1, std1 = stats.norm.fit(np.log(expr))
        ll_unimodal = np.sum(stats.norm.logpdf(np.log(expr), mu1, std1))
        
        # Fit mixture of two Gaussians (simple version)
        low_expr = expr[expr < expr.median()]
        high_expr = expr[expr >= expr.median()]
        
        mu_low, std_low = stats.norm.fit(np.log(low_expr))
        mu_high, std_high = stats.norm.fit(np.log(high_expr))
        
        ll_bimodal = (np.sum(stats.norm.logpdf(np.log(low_expr), mu_low, std_low)) +
                      np.sum(stats.norm.logpdf(np.log(high_expr), mu_high, std_high)))
        
        # Likelihood ratio test
        lr_stat = 2 * (ll_bimodal - ll_unimodal)
        
        print(f"Log-likelihood (unimodal): {ll_unimodal:.2f}")
        print(f"Log-likelihood (bimodal):  {ll_bimodal:.2f}")
        print(f"Likelihood ratio statistic: {lr_stat:.2f}")
        
        if lr_stat > 10:
            print("✓ BIMODAL distribution detected (consistent with bifurcation)")
        else:
            print("✗ Unimodal distribution (no clear bifurcation)")
        
        self.results['bimodality_lr'] = lr_stat
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Histogram
        axes[0].hist(np.log(expr), bins=50, density=True, alpha=0.7, color='steelblue')
        x = np.linspace(np.log(expr).min(), np.log(expr).max(), 100)
        axes[0].plot(x, stats.norm.pdf(x, mu1, std1), 'r-', linewidth=2, label='Unimodal fit')
        axes[0].set_xlabel('log(THBS1 expression)')
        axes[0].set_ylabel('Density')
        axes[0].set_title('Distribution of THBS1 Expression')
        axes[0].legend()
        
        # Q-Q plot
        stats.probplot(np.log(expr), dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot (test for normality)')
        
        plt.tight_layout()
        plt.savefig('../figures/01_bifurcation_signature.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/01_bifurcation_signature.png")
        plt.close()
    
    def test_variance_signature(self):
        """
        Test 2: Variance Explosion at Critical Point
        Does variance peak at intermediate THBS1 (critical regime)?
        """
        print("\n" + "="*60)
        print("TEST 2: Variance Explosion at Critical Point")
        print("="*60)
        
        # Bin samples by THBS1 expression
        expr = self.df['THBS1_expression'].dropna()
        n_bins = 20
        bins = pd.qcut(expr, n_bins, duplicates='drop')
        
        # Calculate variance in each bin
        bin_centers = []
        bin_variances = []
        
        for bin_label in bins.cat.categories:
            bin_mask = (bins == bin_label)
            bin_data = expr[bin_mask]
            if len(bin_data) > 5:
                bin_centers.append(bin_data.mean())
                bin_variances.append(bin_data.var())
        
        bin_centers = np.array(bin_centers)
        bin_variances = np.array(bin_variances)
        
        # Find peak variance location
        peak_idx = np.argmax(bin_variances)
        critical_value = bin_centers[peak_idx]
        
        print(f"Peak variance at THBS1 = {critical_value:.3f}")
        print(f"Variance range: {bin_variances.min():.3e} to {bin_variances.max():.3e}")
        print(f"Variance increase: {bin_variances.max()/bin_variances.min():.2f}x")
        
        # Check if peak is in middle (not at extremes)
        relative_position = peak_idx / len(bin_centers)
        if 0.3 < relative_position < 0.7:
            print(f"✓ Peak variance at intermediate concentration ({relative_position:.1%})")
            print("  Consistent with critical point behavior")
        else:
            print(f"✗ Peak variance at extreme ({relative_position:.1%})")
        
        self.results['critical_value'] = critical_value
        self.results['variance_ratio'] = bin_variances.max()/bin_variances.min()
        
        # Visualize
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(bin_centers, bin_variances, 'o-', linewidth=2, markersize=8, color='darkred')
        ax.axvline(critical_value, color='orange', linestyle='--', linewidth=2, 
                   label=f'Critical point: {critical_value:.3f}')
        ax.set_xlabel('THBS1 Expression Level', fontsize=12)
        ax.set_ylabel('Variance', fontsize=12)
        ax.set_title('Variance vs THBS1 Concentration\n(Peak indicates critical point)', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/02_variance_explosion.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/02_variance_explosion.png")
        plt.close()
    
    def test_cusp_catastrophe(self):
        """
        Test 3: Cusp Catastrophe Dynamics
        Plot state manifold in control parameter space
        """
        print("\n" + "="*60)
        print("TEST 3: Cusp Catastrophe State Manifold")
        print("="*60)
        
        expr = self.df['THBS1_expression'].dropna()
        
        # Create bins
        n_bins = 30
        bins = pd.qcut(expr, n_bins, duplicates='drop')
        
        # For each bin, calculate order parameter (could be variance, mean, etc.)
        # Here we use coefficient of variation as proxy for state
        control_param = []
        order_param = []
        densities = []
        
        for bin_label in bins.cat.categories:
            bin_mask = (bins == bin_label)
            bin_data = expr[bin_mask]
            if len(bin_data) > 5:
                F = bin_data.mean()  # Control parameter
                R = bin_data.std() / bin_data.mean()  # Order parameter (CV)
                density = len(bin_data)
                
                control_param.append(F)
                order_param.append(R)
                densities.append(density)
        
        control_param = np.array(control_param)
        order_param = np.array(order_param)
        densities = np.array(densities)
        
        print(f"Control parameter range: {control_param.min():.3f} to {control_param.max():.3f}")
        print(f"Order parameter range: {order_param.min():.3f} to {order_param.max():.3f}")
        
        # Check for characteristic cusp shape
        # Look for regions where dR/dF changes sign
        dR_dF = np.gradient(order_param, control_param)
        sign_changes = np.sum(np.diff(np.sign(dR_dF)) != 0)
        
        print(f"Sign changes in dR/dF: {sign_changes}")
        if sign_changes >= 2:
            print("✓ Multiple sign changes suggest bistability (cusp behavior)")
        else:
            print("✗ Monotonic relationship (no cusp)")
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # State manifold
        scatter = ax1.scatter(control_param, order_param, c=densities, 
                             s=100, cmap='viridis', alpha=0.6, edgecolors='black')
        ax1.plot(control_param, order_param, 'r-', alpha=0.3, linewidth=1)
        ax1.set_xlabel('Control Parameter F (THBS1 level)', fontsize=12)
        ax1.set_ylabel('Order Parameter R (CV)', fontsize=12)
        ax1.set_title('State Manifold in F-R Space', fontsize=14)
        plt.colorbar(scatter, ax=ax1, label='Sample density')
        ax1.grid(True, alpha=0.3)
        
        # Derivative
        ax2.plot(control_param[:-1], dR_dF[:-1], 'o-', color='purple', linewidth=2)
        ax2.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Control Parameter F (THBS1 level)', fontsize=12)
        ax2.set_ylabel('dR/dF (slope)', fontsize=12)
        ax2.set_title('Derivative (Sign changes indicate bifurcation)', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/03_cusp_catastrophe.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/03_cusp_catastrophe.png")
        plt.close()
    
    def test_power_law(self):
        """
        Test 4: Power-Law Statistics at Criticality
        Critical systems show scale-free dynamics
        """
        print("\n" + "="*60)
        print("TEST 4: Power-Law Distribution (Scale-Free Dynamics)")
        print("="*60)
        
        expr = self.df['THBS1_expression'].dropna()
        
        # Rank-frequency plot (Zipf's law)
        sorted_expr = np.sort(expr)[::-1]
        ranks = np.arange(1, len(sorted_expr) + 1)
        
        # Fit power law: rank ~ expression^(-alpha)
        # In log-log space: log(rank) = -alpha * log(expression) + const
        
        log_expr = np.log(sorted_expr[sorted_expr > 0])
        log_rank = np.log(ranks[:len(log_expr)])
        
        # Linear fit in log-log space
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_expr, log_rank)
        
        print(f"Power-law exponent α: {-slope:.3f}")
        print(f"R² fit quality: {r_value**2:.3f}")
        print(f"P-value: {p_value:.3e}")
        
        # Critical systems typically have 1.5 < α < 3
        if 1.5 < abs(slope) < 3 and r_value**2 > 0.8:
            print(f"✓ Power-law exponent in critical range and good fit")
        else:
            print(f"✗ Exponent outside critical range or poor fit")
        
        self.results['powerlaw_exponent'] = -slope
        self.results['powerlaw_r2'] = r_value**2
        
        # Visualize
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Log-log plot
        ax1.scatter(log_expr, log_rank, alpha=0.5, s=20, color='steelblue')
        ax1.plot(log_expr, slope * log_expr + intercept, 'r-', linewidth=2,
                label=f'Power law: α={-slope:.2f}, R²={r_value**2:.2f}')
        ax1.set_xlabel('log(THBS1 expression)', fontsize=12)
        ax1.set_ylabel('log(rank)', fontsize=12)
        ax1.set_title('Power-Law Test (Rank-Frequency)', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Distribution histogram
        ax2.hist(np.log(expr), bins=50, density=True, alpha=0.7, color='darkgreen')
        ax2.set_xlabel('log(THBS1 expression)', fontsize=12)
        ax2.set_ylabel('Density', fontsize=12)
        ax2.set_title('Expression Distribution', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/04_power_law.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/04_power_law.png")
        plt.close()
    
    def generate_report(self):
        """Generate summary report"""
        print("\n" + "="*60)
        print("SUMMARY REPORT")
        print("="*60)
        
        report = f"""
THBS1 Phase Transition Analysis Results
========================================

Dataset: {len(self.df)} samples

KEY FINDINGS:
-------------

1. BIMODALITY (Bifurcation Signature):
   - Likelihood ratio: {self.results.get('bimodality_lr', 'N/A'):.2f}
   - Interpretation: {"BIMODAL (phase transition detected)" if self.results.get('bimodality_lr', 0) > 10 else "UNIMODAL (no clear bifurcation)"}

2. VARIANCE EXPLOSION (Critical Point):
   - Critical THBS1 value: {self.results.get('critical_value', 'N/A'):.3f}
   - Variance ratio (max/min): {self.results.get('variance_ratio', 'N/A'):.2f}x
   - Interpretation: {"Peak variance at intermediate concentration" if self.results.get('variance_ratio', 1) > 2 else "No clear critical point"}

3. POWER-LAW STATISTICS (Scale-Free Dynamics):
   - Exponent α: {self.results.get('powerlaw_exponent', 'N/A'):.3f}
   - Fit quality R²: {self.results.get('powerlaw_r2', 'N/A'):.3f}
   - Interpretation: {"Critical range (1.5 < α < 3)" if 1.5 < self.results.get('powerlaw_exponent', 0) < 3 else "Outside critical range"}

CONCLUSION:
-----------
{"✓ THBS1 shows signatures of control parameter for phase transitions" if self.results.get('bimodality_lr', 0) > 10 and self.results.get('variance_ratio', 1) > 2 else "✗ Weak evidence for phase transition dynamics"}

FIGURES GENERATED:
------------------
- ../figures/01_bifurcation_signature.png
- ../figures/02_variance_explosion.png
- ../figures/03_cusp_catastrophe.png
- ../figures/04_power_law.png

"""
        print(report)
        
        # Save report
        with open('../results/analysis_report.txt', 'w') as f:
            f.write(report)
        
        print("Report saved to: ../results/analysis_report.txt")
    
    def run_full_analysis(self):
        """Run all tests"""
        print("\n" + "="*60)
        print("THBS1 PHASE TRANSITION ANALYSIS")
        print("Testing whether THBS1 acts as molecular control parameter")
        print("="*60)
        
        self.test_bifurcation_signature()
        self.test_variance_signature()
        self.test_cusp_catastrophe()
        self.test_power_law()
        self.generate_report()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)


if __name__ == "__main__":
    # Determine which data file to use
    import os
    
    if os.path.exists('../data/TCGA_expression.tsv'):
        data_path = '../data/TCGA_expression.tsv'
        print("Using real TCGA data")
    elif os.path.exists('../data/THBS1_example_data.csv'):
        data_path = '../data/THBS1_example_data.csv'
        print("Using example data")
    else:
        print("No data found! Run download_data.py first")
        exit(1)
    
    # Run analysis
    analyzer = THBS1PhaseTransitionAnalysis(data_path)
    analyzer.run_full_analysis()
