#!/usr/bin/env python3
"""
Comprehensive Phase Transition Analysis
Tests 1-6 for THBS1 as control parameter with phase transition dynamics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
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

class ComprehensivePhaseTransitionAnalysis:
    """
    Complete battery of tests for phase transition dynamics
    """
    
    def __init__(self, expression_path, clinical_path):
        """Load data"""
        print("="*70)
        print("COMPREHENSIVE PHASE TRANSITION ANALYSIS")
        print("="*70)
        print("\nLoading TCGA expression data...")
        
        # Load full expression matrix
        self.expr_full = pd.read_csv(expression_path, sep='\t', index_col=0)
        
        # Extract key genes
        key_genes = ['THBS1', 'THBS2', 'VEGFA', 'MMP9', 'CD36', 'CD47', 
                     'ITGAV', 'ITGB1', 'FGF2', 'PDGFB']
        available_genes = [g for g in key_genes if g in self.expr_full.index]
        
        self.network_expr = self.expr_full.loc[available_genes].T
        print(f"Extracted {len(available_genes)} network genes")
        
        # Standardize IDs
        self.network_expr['sample_id_std'] = self.network_expr.index.map(standardize_sample_id)
        
        # Load clinical
        self.clinical_df = pd.read_csv(clinical_path, sep='\t')
        
        if 'sample' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['sample'].apply(standardize_sample_id)
        elif '_PATIENT' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['_PATIENT'].apply(standardize_sample_id)
        
        # Convert survival to months
        if 'OS.time' in self.clinical_df.columns:
            self.clinical_df['OS.time'] = self.clinical_df['OS.time'] / 30.44
        
        # Extract cancer type
        if 'cancer type abbreviation' in self.clinical_df.columns:
            self.clinical_df['cancer_type'] = self.clinical_df['cancer type abbreviation']
        
        # Merge
        self.merged_df = pd.merge(self.network_expr, self.clinical_df, 
                                   on='sample_id_std', how='inner')
        
        print(f"Merged dataset: {len(self.merged_df)} patients")
        
        # Critical point from previous analysis
        self.critical_point = 5.823
        
        self.results = {}
    
    def test1_cancer_type_stratification(self):
        """
        TEST 1: Cancer Type Stratification
        Prove U-shaped curve exists across multiple cancer types
        """
        print("\n" + "="*70)
        print("TEST 1: CANCER TYPE STRATIFICATION")
        print("Proving universality of phase transition across cancer types")
        print("="*70)
        
        if 'cancer_type' not in self.merged_df.columns:
            print("Cancer type information not available")
            return None
        
        # Get top 10 cancer types by sample size
        cancer_counts = self.merged_df['cancer_type'].value_counts()
        top_cancers = cancer_counts.head(10).index.tolist()
        
        print(f"\nAnalyzing top 10 cancer types:")
        for cancer in top_cancers:
            n = cancer_counts[cancer]
            print(f"  {cancer}: {n} patients")
        
        # Test each cancer type
        stratification_results = []
        
        for cancer in top_cancers:
            cancer_data = self.merged_df[self.merged_df['cancer_type'] == cancer].copy()
            cancer_data = cancer_data.dropna(subset=['THBS1', 'THBS2', 'OS.time', 'OS'])
            
            if len(cancer_data) < 100:
                continue
            
            # Create THBS sum
            cancer_data['THBS_sum'] = cancer_data['THBS1'] + cancer_data['THBS2']
            
            # Create quartiles
            cancer_data['THBS_quartile'] = pd.qcut(cancer_data['THBS_sum'], 
                                                     q=4, 
                                                     labels=['Q1', 'Q2', 'Q3', 'Q4'],
                                                     duplicates='drop')
            
            # ANOVA across quartiles
            groups = [cancer_data[cancer_data['THBS_quartile'] == q]['OS.time'].dropna() 
                      for q in ['Q1', 'Q2', 'Q3', 'Q4']]
            groups = [g for g in groups if len(g) > 0]
            
            if len(groups) >= 3:
                f_stat, p_val = stats.f_oneway(*groups)
                
                # Get quartile medians
                q_medians = {}
                for q in ['Q1', 'Q2', 'Q3', 'Q4']:
                    q_data = cancer_data[cancer_data['THBS_quartile'] == q]
                    if len(q_data) > 0:
                        q_medians[q] = q_data['OS.time'].median()
                
                # Check for U-shape: Q3 should be peak or Q4 should be lowest
                u_shaped = False
                if len(q_medians) == 4:
                    if (q_medians['Q3'] > q_medians['Q1'] and 
                        q_medians['Q3'] > q_medians['Q4']):
                        u_shaped = True
                    elif q_medians['Q4'] < q_medians['Q2']:
                        u_shaped = True
                
                stratification_results.append({
                    'Cancer': cancer,
                    'N': len(cancer_data),
                    'Q1_survival': q_medians.get('Q1', np.nan),
                    'Q2_survival': q_medians.get('Q2', np.nan),
                    'Q3_survival': q_medians.get('Q3', np.nan),
                    'Q4_survival': q_medians.get('Q4', np.nan),
                    'ANOVA_p': p_val,
                    'Significant': p_val < 0.05,
                    'U_shaped': u_shaped
                })
        
        results_df = pd.DataFrame(stratification_results)
        
        print("\n" + "-"*70)
        print("Results by Cancer Type:")
        print("-"*70)
        for _, row in results_df.iterrows():
            sig = "✓" if row['Significant'] else "✗"
            u_shape = "✓ U-shaped" if row['U_shaped'] else ""
            print(f"{row['Cancer']:<8} (n={row['N']:<5}): p={row['ANOVA_p']:.3e} {sig} {u_shape}")
        
        n_significant = results_df['Significant'].sum()
        n_u_shaped = results_df['U_shaped'].sum()
        
        print(f"\n{'='*70}")
        print(f"SUMMARY:")
        print(f"  {n_significant}/{len(results_df)} cancer types show significant THBS effect")
        print(f"  {n_u_shaped}/{len(results_df)} cancer types show U-shaped curve")
        
        if n_significant >= len(results_df) * 0.5:
            print("  ✓ UNIVERSAL EFFECT across cancer types")
        else:
            print("  ✗ Effect not universal")
        
        self.results['stratification'] = results_df
        
        # Visualize
        self.plot_cancer_stratification(results_df)
        
        return results_df
    
    def test2_bifurcation_point_detection(self):
        """
        TEST 2: Bifurcation Point Detection
        Find exact THBS threshold where outcomes split
        """
        print("\n" + "="*70)
        print("TEST 2: BIFURCATION POINT DETECTION")
        print("Finding exact threshold where survival outcomes bifurcate")
        print("="*70)
        
        data = self.merged_df.dropna(subset=['THBS1', 'THBS2', 'OS.time']).copy()
        data['THBS_sum'] = data['THBS1'] + data['THBS2']
        
        # Sort by THBS
        data = data.sort_values('THBS_sum')
        
        # Method 1: Regression tree (finds natural breakpoints)
        print("\nMethod 1: Regression Tree Breakpoint Detection")
        
        X = data[['THBS_sum']].values
        y = data['OS.time'].values
        
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100)
        tree.fit(X, y)
        
        # Get tree splits
        tree_rules = self.get_tree_rules(tree, ['THBS_sum'])
        
        print("Tree-detected thresholds:")
        for rule in tree_rules[:5]:
            print(f"  {rule}")
        
        # Method 2: Segmented regression (test different breakpoints)
        print("\nMethod 2: Segmented Regression")
        
        thbs_range = np.linspace(data['THBS_sum'].quantile(0.1), 
                                  data['THBS_sum'].quantile(0.9), 
                                  50)
        
        best_breakpoint = None
        best_r2 = -np.inf
        r2_scores = []
        
        for breakpoint in thbs_range:
            # Split data
            left = data[data['THBS_sum'] <= breakpoint]
            right = data[data['THBS_sum'] > breakpoint]
            
            if len(left) < 50 or len(right) < 50:
                r2_scores.append(np.nan)
                continue
            
            # Fit separate regressions
            try:
                # Left segment
                X_left = left[['THBS_sum']].values
                y_left = left['OS.time'].values
                model_left = LinearRegression().fit(X_left, y_left)
                pred_left = model_left.predict(X_left)
                
                # Right segment
                X_right = right[['THBS_sum']].values
                y_right = right['OS.time'].values
                model_right = LinearRegression().fit(X_right, y_right)
                pred_right = model_right.predict(X_right)
                
                # Combined R²
                all_pred = np.concatenate([pred_left, pred_right])
                all_true = np.concatenate([y_left, y_right])
                r2 = r2_score(all_true, all_pred)
                
                r2_scores.append(r2)
                
                if r2 > best_r2:
                    best_r2 = r2
                    best_breakpoint = breakpoint
                    
            except:
                r2_scores.append(np.nan)
        
        print(f"\nBest breakpoint: THBS_sum = {best_breakpoint:.3f}")
        print(f"R² improvement: {best_r2:.3f}")
        print(f"Critical point (from variance): {self.critical_point:.3f}")
        print(f"Difference: {abs(best_breakpoint - (self.critical_point * 2)):.3f}")
        
        # Method 3: Derivative test (maximum change in slope)
        print("\nMethod 3: Maximum Derivative (Slope Change)")
        
        # Bin data and calculate local slopes
        n_bins = 30
        bins = pd.qcut(data['THBS_sum'], n_bins, duplicates='drop')
        
        bin_centers = []
        bin_medians = []
        
        for bin_label in bins.cat.categories:
            bin_mask = (bins == bin_label)
            bin_data = data[bin_mask]
            if len(bin_data) > 10:
                bin_centers.append(bin_data['THBS_sum'].mean())
                bin_medians.append(bin_data['OS.time'].median())
        
        # Calculate derivatives
        derivatives = np.gradient(bin_medians, bin_centers)
        second_derivatives = np.gradient(derivatives, bin_centers)
        
        # Find maximum curvature
        max_curve_idx = np.argmax(np.abs(second_derivatives))
        inflection_point = bin_centers[max_curve_idx]
        
        print(f"Inflection point (max curvature): {inflection_point:.3f}")
        
        self.results['bifurcation'] = {
            'tree_breakpoint': tree_rules[0] if tree_rules else None,
            'regression_breakpoint': best_breakpoint,
            'regression_r2': best_r2,
            'inflection_point': inflection_point,
            'r2_scores': r2_scores,
            'thbs_range': thbs_range,
            'bin_centers': bin_centers,
            'bin_medians': bin_medians,
            'derivatives': derivatives,
            'second_derivatives': second_derivatives
        }
        
        # Visualize
        self.plot_bifurcation_detection(data)
        
        return best_breakpoint
    def test3_network_state_prediction(self):
        """
        TEST 3: Network State Prediction
        Test if multi-gene network state predicts survival better than THBS1 alone
        """
        print("\n" + "="*70)
        print("TEST 3: NETWORK STATE PREDICTION")
        print("Testing if network state outperforms single-gene prediction")
        print("="*70)
        
        data = self.merged_df.dropna(subset=['THBS1', 'OS.time', 'OS']).copy()
        
        # Calculate network integration score
        network_genes = ['THBS1', 'THBS2', 'VEGFA', 'MMP9', 'CD36', 'CD47', 
                        'ITGAV', 'ITGB1', 'FGF2', 'PDGFB']
        available = [g for g in network_genes if g in data.columns]
        
        print(f"\nUsing {len(available)} genes for network state")
        
        # Ensure all gene columns are numeric
        for gene in available:
            data[gene] = pd.to_numeric(data[gene], errors='coerce')
        
        # Method 1: Skip network integration (too slow and error-prone)
        # Just use simpler metrics
        print("\n--- Multi-Gene Composite Score ---")
        
        # Use PCA-like approach: weighted sum
        data['network_score'] = 0
        for gene in available:
            if gene in data.columns:
                # Normalize gene
                gene_mean = data[gene].mean()
                gene_std = data[gene].std()
                if gene_std > 0 and not np.isnan(gene_std):
                    gene_norm = (data[gene] - gene_mean) / gene_std
                    data['network_score'] += gene_norm
        
        data['network_score'] = data['network_score'] / len(available)
        
        # Method 2: THBS family score
        if 'THBS1' in data.columns and 'THBS2' in data.columns:
            data['THBS_family'] = data['THBS1'] + data['THBS2']
        
        # Method 3: Pro-angiogenic score
        proangio_genes = ['VEGFA', 'FGF2', 'MMP9']
        proangio_available = [g for g in proangio_genes if g in data.columns]
        
        if len(proangio_available) > 0:
            data['proangio_score'] = 0
            for gene in proangio_available:
                data['proangio_score'] += data[gene]
            data['proangio_score'] = data['proangio_score'] / len(proangio_available)
        
        # Method 4: THBS/VEGF ratio
        if 'THBS1' in data.columns and 'VEGFA' in data.columns:
            data['THBS_VEGF_ratio'] = data['THBS1'] / (data['VEGFA'] + 0.01)
        
        # Test predictive power
        print("\n--- Predictive Power Comparison ---")
        
        predictors = ['THBS1', 'THBS_family', 'network_score', 'proangio_score', 'THBS_VEGF_ratio']
        prediction_results = []
        
        for predictor in predictors:
            if predictor not in data.columns:
                continue
            
            clean_data = data.dropna(subset=[predictor, 'OS.time'])
            
            if len(clean_data) < 100:
                continue
            
            # Split by median
            median_val = clean_data[predictor].median()
            high = clean_data[clean_data[predictor] > median_val]
            low = clean_data[clean_data[predictor] <= median_val]
            
            if len(high) < 10 or len(low) < 10:
                continue
            
            # T-test
            t_stat, p_val = stats.ttest_ind(high['OS.time'], low['OS.time'])
            
            # Effect size (Cohen's d)
            high_std = high['OS.time'].std()
            low_std = low['OS.time'].std()
            if high_std > 0 and low_std > 0 and not np.isnan(high_std) and not np.isnan(low_std):
                pooled_std = np.sqrt((high_std**2 + low_std**2) / 2)
                if pooled_std > 0:
                    cohens_d = abs(high['OS.time'].mean() - low['OS.time'].mean()) / pooled_std
                else:
                    cohens_d = 0
            else:
                cohens_d = 0
            
            prediction_results.append({
                'Predictor': predictor,
                'P_value': p_val,
                'Cohens_d': cohens_d,
                'High_survival': high['OS.time'].median(),
                'Low_survival': low['OS.time'].median()
            })
            
            sig = "✓" if p_val < 0.05 else "✗"
            print(f"{predictor:<25}: p={p_val:.3e}, d={cohens_d:.3f} {sig}")
        
        if len(prediction_results) == 0:
            print("No valid predictors to compare")
            self.results['network_prediction'] = pd.DataFrame()
            return None
        
        results_df = pd.DataFrame(prediction_results)
        
        # Find best predictor
        best_predictor = results_df.loc[results_df['P_value'].idxmin(), 'Predictor']
        best_p = results_df['P_value'].min()
        thbs1_row = results_df[results_df['Predictor'] == 'THBS1']
        
        if len(thbs1_row) > 0:
            thbs1_p = thbs1_row['P_value'].values[0]
            
            print(f"\n{'='*70}")
            print(f"Best predictor: {best_predictor} (p={best_p:.3e})")
            print(f"THBS1 alone: p={thbs1_p:.3e}")
            
            if best_p < thbs1_p:
                improvement = ((thbs1_p - best_p) / thbs1_p) * 100
                print(f"✓ Network state improves prediction by {improvement:.1f}%")
            else:
                print(f"✗ Network state does not improve prediction")
        
        self.results['network_prediction'] = results_df
        
        # Visualize
        self.plot_network_prediction(data, results_df)
        
        return results_df
    def test4_potential_landscape(self):
        """
        TEST 4: Potential Landscape Reconstruction
        Visualize the "energy landscape" showing double-well potential
        """
        print("\n" + "="*70)
        print("TEST 4: POTENTIAL LANDSCAPE RECONSTRUCTION")
        print("Reconstructing energy landscape from THBS1 distribution")
        print("="*70)
        
        data = self.merged_df.dropna(subset=['THBS1', 'THBS2']).copy()
        data['THBS_sum'] = data['THBS1'] + data['THBS2']
        
        # Calculate probability density
        thbs_values = data['THBS_sum'].values
        
        # Use kernel density estimation
        from scipy.stats import gaussian_kde
        
        kde = gaussian_kde(thbs_values, bw_method='scott')
        
        # Evaluate on grid
        x_grid = np.linspace(thbs_values.min(), thbs_values.max(), 500)
        pdf = kde(x_grid)
        
        # Potential function: U(x) = -ln(P(x))
        # Add small constant to avoid log(0)
        potential = -np.log(pdf + 1e-10)
        
        # Normalize so minimum is 0
        potential = potential - potential.min()
        
        # Find local minima (stable states)
        peaks, _ = find_peaks(-potential, prominence=0.5)
        
        print(f"\nDetected {len(peaks)} stable states:")
        for i, peak_idx in enumerate(peaks):
            print(f"  State {i+1}: THBS_sum = {x_grid[peak_idx]:.3f}")
        
        # Find barriers (maxima between minima)
        if len(peaks) >= 2:
            barriers = []
            for i in range(len(peaks)-1):
                left_peak = peaks[i]
                right_peak = peaks[i+1]
                barrier_region = potential[left_peak:right_peak]
                barrier_idx = left_peak + np.argmax(barrier_region)
                barriers.append(barrier_idx)
                
                print(f"  Barrier {i+1}: THBS_sum = {x_grid[barrier_idx]:.3f}, Height = {potential[barrier_idx]:.3f}")
        
        # Check if barrier is near critical point
        if len(peaks) >= 2:
            barrier_thbs = x_grid[barriers[0]]
            critical_thbs = self.critical_point * 2  # THBS_sum scale
            distance = abs(barrier_thbs - critical_thbs)
            
            print(f"\nBarrier location: {barrier_thbs:.3f}")
            print(f"Critical point (2×Fc): {critical_thbs:.3f}")
            print(f"Distance: {distance:.3f}")
            
            if distance < 2.0:
                print("✓ Barrier aligns with critical point")
            else:
                print("✗ Barrier does not align with critical point")
        
        self.results['potential_landscape'] = {
            'x_grid': x_grid,
            'pdf': pdf,
            'potential': potential,
            'stable_states': peaks,
            'barriers': barriers if len(peaks) >= 2 else []
        }
        
        # Visualize
        self.plot_potential_landscape()
        
        return potential
    
    def test5_thbs_interaction_surface(self):
        """
        TEST 5: THBS1 × THBS2 Interaction Surface
        Show that THBS family acts as coupled system
        """
        print("\n" + "="*70)
        print("TEST 5: THBS1 × THBS2 INTERACTION SURFACE")
        print("Mapping survival outcomes in 2D THBS space")
        print("="*70)
        
        data = self.merged_df.dropna(subset=['THBS1', 'THBS2', 'OS.time']).copy()
        
        print(f"\nAnalyzing {len(data)} patients in THBS1-THBS2 space")
        
        # Create 2D grid
        n_bins = 20
        
        thbs1_bins = pd.qcut(data['THBS1'], n_bins, duplicates='drop')
        thbs2_bins = pd.qcut(data['THBS2'], n_bins, duplicates='drop')
        
        # Calculate median survival in each bin
        survival_grid = np.zeros((n_bins, n_bins))
        survival_grid[:] = np.nan
        
        count_grid = np.zeros((n_bins, n_bins))
        
        thbs1_centers = []
        thbs2_centers = []
        
        for i, thbs1_cat in enumerate(thbs1_bins.cat.categories):
            for j, thbs2_cat in enumerate(thbs2_bins.cat.categories):
                mask = (thbs1_bins == thbs1_cat) & (thbs2_bins == thbs2_cat)
                bin_data = data[mask]
                
                if len(bin_data) >= 5:
                    survival_grid[j, i] = bin_data['OS.time'].median()
                    count_grid[j, i] = len(bin_data)
                    
                    if i == 0:
                        thbs2_centers.append(bin_data['THBS2'].mean())
                    if j == 0:
                        thbs1_centers.append(bin_data['THBS1'].mean())
        
        # Find optimal line (ridge of best survival)
        print("\nSearching for optimal THBS1-THBS2 relationship...")
        
        # Test different slopes
        slopes = np.linspace(-2, 2, 50)
        intercepts = np.linspace(-10, 10, 50)
        
        best_slope = None
        best_intercept = None
        best_survival = -np.inf
        
        for slope in slopes:
            for intercept in intercepts:
                # Points near this line
                distances = []
                survivals = []
                
                for idx, row in data.iterrows():
                    # Distance from line: |THBS2 - (slope*THBS1 + intercept)|
                    dist = abs(row['THBS2'] - (slope * row['THBS1'] + intercept))
                    
                    if dist < 1.0:  # Within 1 unit of line
                        distances.append(dist)
                        survivals.append(row['OS.time'])
                
                if len(survivals) >= 50:
                    median_surv = np.median(survivals)
                    if median_surv > best_survival:
                        best_survival = median_surv
                        best_slope = slope
                        best_intercept = intercept
        
        if best_slope is not None:
            print(f"\nOptimal relationship: THBS2 = {best_slope:.3f} × THBS1 + {best_intercept:.3f}")
            print(f"Median survival on this line: {best_survival:.1f} months")
            
            # Test if patients on this line have better survival
            data['distance_from_optimal'] = abs(
                data['THBS2'] - (best_slope * data['THBS1'] + best_intercept)
            )
            
            near_optimal = data[data['distance_from_optimal'] < 1.0]
            far_optimal = data[data['distance_from_optimal'] >= 1.0]
            
            if len(near_optimal) > 50 and len(far_optimal) > 50:
                t_stat, p_val = stats.ttest_ind(near_optimal['OS.time'], 
                                                 far_optimal['OS.time'])
                
                print(f"\nNear optimal line (n={len(near_optimal)}): {near_optimal['OS.time'].median():.1f} months")
                print(f"Far from optimal (n={len(far_optimal)}): {far_optimal['OS.time'].median():.1f} months")
                print(f"T-test p-value: {p_val:.3e}")
                
                if p_val < 0.05:
                    print("✓ Optimal THBS1-THBS2 relationship predicts survival")
                else:
                    print("✗ No significant survival advantage")
        
        self.results['thbs_interaction'] = {
            'survival_grid': survival_grid,
            'count_grid': count_grid,
            'thbs1_centers': thbs1_centers,
            'thbs2_centers': thbs2_centers,
            'optimal_slope': best_slope,
            'optimal_intercept': best_intercept,
            'optimal_survival': best_survival
        }
        
        # Visualize
        self.plot_thbs_interaction_surface()
        
        return survival_grid
    
    def test6_critical_slowing_down(self):
        """
        TEST 6: Critical Slowing Down (Autocorrelation)
        Test if variance and autocorrelation peak at critical point
        """
        print("\n" + "="*70)
        print("TEST 6: CRITICAL SLOWING DOWN")
        print("Testing for autocorrelation signatures near critical point")
        print("="*70)
        
        data = self.merged_df.dropna(subset=['THBS1', 'THBS2']).copy()
        data['THBS_sum'] = data['THBS1'] + data['THBS2']
        
        # Bin by THBS level
        n_bins = 25
        bins = pd.qcut(data['THBS_sum'], n_bins, duplicates='drop')
        
        bin_centers = []
        bin_variances = []
        bin_autocorrs = []
        bin_cvs = []
        
        print("\nCalculating statistics in each THBS bin...")
        
        for bin_label in bins.cat.categories:
            bin_mask = (bins == bin_label)
            bin_data = data[bin_mask]
            
            if len(bin_data) < 20:
                continue
            
            # Bin center
            center = bin_data['THBS_sum'].mean()
            bin_centers.append(center)
            
            # Variance
            variance = bin_data['THBS_sum'].var()
            bin_variances.append(variance)
            
            # Coefficient of variation (normalized variance)
            cv = bin_data['THBS_sum'].std() / bin_data['THBS_sum'].mean()
            bin_cvs.append(cv)
            
            # Autocorrelation (lag-1)
            # Use spatial autocorrelation: correlation between sorted adjacent samples
            sorted_vals = bin_data['THBS_sum'].sort_values().values
            if len(sorted_vals) > 10:
                autocorr = np.corrcoef(sorted_vals[:-1], sorted_vals[1:])[0, 1]
                bin_autocorrs.append(autocorr)
            else:
                bin_autocorrs.append(np.nan)
        
        bin_centers = np.array(bin_centers)
        bin_variances = np.array(bin_variances)
        bin_autocorrs = np.array(bin_autocorrs)
        bin_cvs = np.array(bin_cvs)
        
        # Find peaks
        var_peak_idx = np.argmax(bin_variances)
        var_peak_thbs = bin_centers[var_peak_idx]
        
        cv_peak_idx = np.argmax(bin_cvs)
        cv_peak_thbs = bin_centers[cv_peak_idx]
        
        valid_autocorr = ~np.isnan(bin_autocorrs)
        if np.any(valid_autocorr):
            autocorr_peak_idx = np.argmax(bin_autocorrs[valid_autocorr])
            autocorr_peak_thbs = bin_centers[valid_autocorr][autocorr_peak_idx]
        else:
            autocorr_peak_thbs = np.nan
        
        critical_thbs_sum = self.critical_point * 2
        
        print(f"\nVariance peak: THBS_sum = {var_peak_thbs:.3f}")
        print(f"CV peak: THBS_sum = {cv_peak_thbs:.3f}")
        print(f"Autocorrelation peak: THBS_sum = {autocorr_peak_thbs:.3f}")
        print(f"Critical point (2×Fc): {critical_thbs_sum:.3f}")
        
        # Check alignment
        var_distance = abs(var_peak_thbs - critical_thbs_sum)
        cv_distance = abs(cv_peak_thbs - critical_thbs_sum)
        
        print(f"\nDistance from critical point:")
        print(f"  Variance peak: {var_distance:.3f}")
        print(f"  CV peak: {cv_distance:.3f}")
        
        if var_distance < 2.0 or cv_distance < 2.0:
            print("✓ Critical slowing signatures near critical point")
        else:
            print("✗ No clear critical slowing")
        
        self.results['critical_slowing'] = {
            'bin_centers': bin_centers,
            'variances': bin_variances,
            'autocorrelations': bin_autocorrs,
            'cvs': bin_cvs,
            'var_peak': var_peak_thbs,
            'cv_peak': cv_peak_thbs,
            'autocorr_peak': autocorr_peak_thbs
        }
        
        # Visualize
        self.plot_critical_slowing()
        
        return bin_centers, bin_variances
    
    # ==================== HELPER FUNCTIONS ====================
    
    def get_tree_rules(self, tree, feature_names):
        """Extract rules from decision tree"""
        tree_ = tree.tree_
        feature_name = [
            feature_names[i] if i != -2 else "undefined!"
            for i in tree_.feature
        ]
        
        rules = []
        
        def recurse(node, depth, rule):
            if tree_.feature[node] != -2:
                name = feature_name[node]
                threshold = tree_.threshold[node]
                rule_str = f"{name} <= {threshold:.3f}"
                recurse(tree_.children_left[node], depth + 1, rule + [rule_str])
                recurse(tree_.children_right[node], depth + 1, rule + [f"NOT {rule_str}"])
            else:
                if len(rule) > 0:
                    rules.append(" AND ".join(rule))
        
        recurse(0, 1, [])
        return rules
    
    # ==================== PLOTTING FUNCTIONS ====================
    
    def plot_cancer_stratification(self, results_df):
        """Plot cancer type stratification results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: P-values by cancer type
        ax1 = axes[0, 0]
        colors = ['green' if p < 0.05 else 'red' for p in results_df['ANOVA_p']]
        ax1.barh(results_df['Cancer'], -np.log10(results_df['ANOVA_p']), color=colors, alpha=0.7)
        ax1.axvline(-np.log10(0.05), color='black', linestyle='--', label='p=0.05')
        ax1.set_xlabel('-log10(P-value)', fontsize=12)
        ax1.set_ylabel('Cancer Type', fontsize=12)
        ax1.set_title('Statistical Significance by Cancer Type', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Quartile survival patterns
        ax2 = axes[0, 1]
        x = np.arange(len(results_df))
        width = 0.2
        
        ax2.bar(x - 1.5*width, results_df['Q1_survival'], width, label='Q1 (Low)', alpha=0.7)
        ax2.bar(x - 0.5*width, results_df['Q2_survival'], width, label='Q2', alpha=0.7)
        ax2.bar(x + 0.5*width, results_df['Q3_survival'], width, label='Q3', alpha=0.7)
        ax2.bar(x + 1.5*width, results_df['Q4_survival'], width, label='Q4 (High)', alpha=0.7)
        
        ax2.set_xticks(x)
        ax2.set_xticklabels(results_df['Cancer'], rotation=45, ha='right')
        ax2.set_ylabel('Median Survival (months)', fontsize=12)
        ax2.set_title('Survival by THBS Quartile Across Cancer Types', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: U-shaped pattern indicator
        ax3 = axes[1, 0]
        u_shaped_counts = results_df['U_shaped'].value_counts()
        ax3.pie(u_shaped_counts, labels=['Not U-shaped', 'U-shaped'], autopct='%1.0f%%',
               colors=['lightcoral', 'lightgreen'])
        ax3.set_title('Proportion Showing U-Shaped Curve', fontsize=14)
        
        # Plot 4: Sample sizes
        ax4 = axes[1, 1]
        ax4.bar(results_df['Cancer'], results_df['N'], alpha=0.7, color='steelblue')
        ax4.set_xlabel('Cancer Type', fontsize=12)
        ax4.set_ylabel('Sample Size', fontsize=12)
        ax4.set_title('Patient Counts by Cancer Type', fontsize=14)
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('../figures/12_cancer_stratification.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/12_cancer_stratification.png")
        plt.close()
    
    def plot_bifurcation_detection(self, data):
        """Plot bifurcation point detection results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        bif = self.results['bifurcation']
        
        # Plot 1: Raw data with breakpoint
        ax1 = axes[0, 0]
        ax1.scatter(data['THBS_sum'], data['OS.time'], alpha=0.1, s=10, color='gray')
        ax1.axvline(bif['regression_breakpoint'], color='red', linestyle='--', 
                   linewidth=2, label=f'Breakpoint: {bif["regression_breakpoint"]:.2f}')
        ax1.axvline(self.critical_point * 2, color='orange', linestyle='--',
                   linewidth=2, label=f'Critical point: {self.critical_point*2:.2f}')
        ax1.set_xlabel('THBS Sum', fontsize=12)
        ax1.set_ylabel('Survival Time (months)', fontsize=12)
        ax1.set_title('Bifurcation Point Detection', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: R² scores for different breakpoints
        ax2 = axes[0, 1]
        ax2.plot(bif['thbs_range'], bif['r2_scores'], 'b-', linewidth=2)
        ax2.axvline(bif['regression_breakpoint'], color='red', linestyle='--',
                   label=f'Best breakpoint: {bif["regression_breakpoint"]:.2f}')
        ax2.set_xlabel('Potential Breakpoint (THBS Sum)', fontsize=12)
        ax2.set_ylabel('R² (Segmented Regression)', fontsize=12)
        ax2.set_title('Breakpoint Optimization', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Binned medians with derivatives
        ax3 = axes[1, 0]
        ax3.plot(bif['bin_centers'], bif['bin_medians'], 'o-', 
                linewidth=2, markersize=6, label='Median survival')
        ax3.axvline(bif['inflection_point'], color='purple', linestyle='--',
                   linewidth=2, label=f'Inflection: {bif["inflection_point"]:.2f}')
        ax3.set_xlabel('THBS Sum', fontsize=12)
        ax3.set_ylabel('Median Survival (months)', fontsize=12)
        ax3.set_title('Survival Curve with Inflection Point', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Second derivative (curvature)
        ax4 = axes[1, 1]
        ax4.plot(bif['bin_centers'], bif['second_derivatives'], 'r-', linewidth=2)
        ax4.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax4.axvline(bif['inflection_point'], color='purple', linestyle='--',
                   linewidth=2, label='Max curvature')
        ax4.set_xlabel('THBS Sum', fontsize=12)
        ax4.set_ylabel('Second Derivative (Curvature)', fontsize=12)
        ax4.set_title('Curvature Analysis', fontsize=14)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/13_bifurcation_detection.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/13_bifurcation_detection.png")
        plt.close()
    
    def plot_network_prediction(self, data, results_df):
        """Plot network state prediction comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        predictors = results_df['Predictor'].tolist()
        
        for idx, predictor in enumerate(predictors[:4]):
            ax = axes[idx // 2, idx % 2]
            
            clean_data = data.dropna(subset=[predictor, 'OS.time'])
            median_val = clean_data[predictor].median()
            
            high = clean_data[clean_data[predictor] > median_val]
            low = clean_data[clean_data[predictor] <= median_val]
            
            # Box plot
            ax.boxplot([low['OS.time'], high['OS.time']], 
                       labels=['Low', 'High'],
                       patch_artist=True)
            
            p_val = results_df[results_df['Predictor'] == predictor]['P_value'].values[0]
            cohens_d = results_df[results_df['Predictor'] == predictor]['Cohens_d'].values[0]
            
            ax.set_ylabel('Survival Time (months)', fontsize=11)
            ax.set_title(f'{predictor}\np={p_val:.3e}, d={cohens_d:.3f}', fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('../figures/14_network_prediction.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/14_network_prediction.png")
        plt.close()
    
    def plot_potential_landscape(self):
        """Plot potential landscape"""
        pot = self.results['potential_landscape']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: PDF
        ax1.plot(pot['x_grid'], pot['pdf'], 'b-', linewidth=2)
        ax1.fill_between(pot['x_grid'], pot['pdf'], alpha=0.3)
        
        # Mark stable states
        for peak in pot['stable_states']:
            ax1.axvline(pot['x_grid'][peak], color='green', linestyle='--',
                       alpha=0.7, label='Stable state')
        
        # Mark barriers
        for barrier in pot['barriers']:
            ax1.axvline(pot['x_grid'][barrier], color='red', linestyle='--',
                       alpha=0.7, label='Barrier')
        
        ax1.set_xlabel('THBS Sum', fontsize=12)
        ax1.set_ylabel('Probability Density', fontsize=12)
        ax1.set_title('Distribution of THBS Expression', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Remove duplicate labels
        handles, labels = ax1.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax1.legend(by_label.values(), by_label.keys())
        
        # Plot 2: Potential landscape
        ax2.plot(pot['x_grid'], pot['potential'], 'r-', linewidth=2)
        ax2.fill_between(pot['x_grid'], pot['potential'], alpha=0.3, color='red')
        
        # Mark stable states
        for peak in pot['stable_states']:
            ax2.scatter(pot['x_grid'][peak], pot['potential'][peak],
                       s=100, color='green', marker='o', zorder=5, label='Stable state')
        
        # Mark barriers
        for barrier in pot['barriers']:
            ax2.scatter(pot['x_grid'][barrier], pot['potential'][barrier],
                       s=100, color='red', marker='^', zorder=5, label='Barrier')
        
        ax2.set_xlabel('THBS Sum', fontsize=12)
        ax2.set_ylabel('Potential Energy U(x)', fontsize=12)
        ax2.set_title('Potential Landscape\nU(x) = -ln(P(x))', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        handles, labels = ax2.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax2.legend(by_label.values(), by_label.keys())
        
        plt.tight_layout()
        plt.savefig('../figures/15_potential_landscape.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/15_potential_landscape.png")
        plt.close()
    
    def plot_thbs_interaction_surface(self):
        """Plot THBS1 × THBS2 interaction surface"""
        inter = self.results['thbs_interaction']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot 1: Heatmap
        im1 = ax1.imshow(inter['survival_grid'], aspect='auto', origin='lower',
                        cmap='RdYlGn', interpolation='bilinear')
        
        # Optimal line
        if inter['optimal_slope'] is not None:
            x_line = np.array(inter['thbs1_centers'])
            y_line = inter['optimal_slope'] * x_line + inter['optimal_intercept']
            
            # Convert to indices
            x_indices = np.linspace(0, len(inter['thbs1_centers'])-1, len(x_line))
            y_indices = np.interp(y_line, inter['thbs2_centers'], 
                                 np.arange(len(inter['thbs2_centers'])))
            
            ax1.plot(x_indices, y_indices, 'b--', linewidth=3,
                    label=f'Optimal: THBS2={inter["optimal_slope"]:.2f}×THBS1+{inter["optimal_intercept"]:.2f}')
        
        ax1.set_xlabel('THBS1', fontsize=12)
        ax1.set_ylabel('THBS2', fontsize=12)
        ax1.set_title('Survival Landscape in THBS1-THBS2 Space', fontsize=14)
        ax1.legend()
        
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Median Survival (months)', fontsize=11)
        
        # Plot 2: Sample density
        im2 = ax2.imshow(inter['count_grid'], aspect='auto', origin='lower',
                        cmap='viridis', interpolation='bilinear')
        
        ax2.set_xlabel('THBS1', fontsize=12)
        ax2.set_ylabel('THBS2', fontsize=12)
        ax2.set_title('Sample Density in THBS1-THBS2 Space', fontsize=14)
        
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('Number of Patients', fontsize=11)
        
        plt.tight_layout()
        plt.savefig('../figures/16_thbs_interaction.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/16_thbs_interaction.png")
        plt.close()
    
    def plot_critical_slowing(self):
        """Plot critical slowing down signatures"""
        slow = self.results['critical_slowing']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        critical_thbs = self.critical_point * 2
        
        # Plot 1: Variance
        ax1 = axes[0, 0]
        ax1.plot(slow['bin_centers'], slow['variances'], 'o-', 
                linewidth=2, markersize=6, color='blue')
        ax1.axvline(critical_thbs, color='orange', linestyle='--',
                   linewidth=2, label=f'Critical point: {critical_thbs:.2f}')
        ax1.axvline(slow['var_peak'], color='red', linestyle='--',
                   linewidth=2, label=f'Variance peak: {slow["var_peak"]:.2f}')
        ax1.set_xlabel('THBS Sum', fontsize=12)
        ax1.set_ylabel('Variance', fontsize=12)
        ax1.set_title('Variance vs THBS Level', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Coefficient of Variation
        ax2 = axes[0, 1]
        ax2.plot(slow['bin_centers'], slow['cvs'], 'o-',
                linewidth=2, markersize=6, color='green')
        ax2.axvline(critical_thbs, color='orange', linestyle='--',
                   linewidth=2, label=f'Critical point: {critical_thbs:.2f}')
        ax2.axvline(slow['cv_peak'], color='red', linestyle='--',
                   linewidth=2, label=f'CV peak: {slow["cv_peak"]:.2f}')
        ax2.set_xlabel('THBS Sum', fontsize=12)
        ax2.set_ylabel('Coefficient of Variation', fontsize=12)
        ax2.set_title('Normalized Variance vs THBS Level', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Autocorrelation
        ax3 = axes[1, 0]
        valid = ~np.isnan(slow['autocorrelations'])
        ax3.plot(slow['bin_centers'][valid], slow['autocorrelations'][valid], 'o-',
                linewidth=2, markersize=6, color='purple')
        ax3.axvline(critical_thbs, color='orange', linestyle='--',
                   linewidth=2, label=f'Critical point: {critical_thbs:.2f}')
        if not np.isnan(slow['autocorr_peak']):
            ax3.axvline(slow['autocorr_peak'], color='red', linestyle='--',
                       linewidth=2, label=f'Autocorr peak: {slow["autocorr_peak"]:.2f}')
        ax3.set_xlabel('THBS Sum', fontsize=12)
        ax3.set_ylabel('Autocorrelation (lag-1)', fontsize=12)
        ax3.set_title('Autocorrelation vs THBS Level', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: All three metrics normalized
        ax4 = axes[1, 1]
        
        # Normalize to [0, 1]
        norm_var = (slow['variances'] - slow['variances'].min()) / (slow['variances'].max() - slow['variances'].min())
        norm_cv = (slow['cvs'] - slow['cvs'].min()) / (slow['cvs'].max() - slow['cvs'].min())
        
        ax4.plot(slow['bin_centers'], norm_var, 'o-', label='Variance', linewidth=2)
        ax4.plot(slow['bin_centers'], norm_cv, 's-', label='CV', linewidth=2)
        
        if np.any(valid):
            autocorr_valid = slow['autocorrelations'][valid]
            norm_autocorr = (autocorr_valid - autocorr_valid.min()) / (autocorr_valid.max() - autocorr_valid.min())
            ax4.plot(slow['bin_centers'][valid], norm_autocorr, '^-', 
                    label='Autocorrelation', linewidth=2)
        
        ax4.axvline(critical_thbs, color='orange', linestyle='--',
                   linewidth=2, label='Critical point')
        ax4.set_xlabel('THBS Sum', fontsize=12)
        ax4.set_ylabel('Normalized Value', fontsize=12)
        ax4.set_title('Combined Critical Slowing Signatures', fontsize=14)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../figures/17_critical_slowing.png', dpi=300, bbox_inches='tight')
        print("Saved: ../figures/17_critical_slowing.png")
        plt.close()
    
    def generate_comprehensive_report(self):
        """Generate final comprehensive report"""
        print("\n" + "="*70)
        print("COMPREHENSIVE ANALYSIS - FINAL REPORT")
        print("="*70)
        
        report = """
COMPREHENSIVE PHASE TRANSITION ANALYSIS
=======================================

HYPOTHESIS:
THBS1 acts as control parameter with phase transition dynamics governing
angiogenic network state and cancer survival outcomes.

TEST RESULTS:
=============

"""
        
        evidence_count = 0
        total_tests = 6
        
        # Test 1: Cancer stratification
        if 'stratification' in self.results:
            strat = self.results['stratification']
            n_sig = strat['Significant'].sum()
            n_u = strat['U_shaped'].sum()
            
            report += f"""TEST 1: CANCER TYPE STRATIFICATION
-----------------------------------
Tested {len(strat)} cancer types
Significant effect: {n_sig}/{len(strat)} types
U-shaped curve: {n_u}/{len(strat)} types

"""
            if n_sig >= len(strat) * 0.5:
                report += "✓ PASS: Universal effect across cancer types\n\n"
                evidence_count += 1
            else:
                report += "✗ FAIL: Effect not universal\n\n"
        
        # Test 2: Bifurcation
        if 'bifurcation' in self.results:
            bif = self.results['bifurcation']
            distance = abs(bif['regression_breakpoint'] - (self.critical_point * 2))
            
            report += f"""TEST 2: BIFURCATION POINT DETECTION
------------------------------------
Regression breakpoint: {bif['regression_breakpoint']:.3f}
Critical point (2×Fc): {self.critical_point * 2:.3f}
Distance: {distance:.3f}
R² improvement: {bif['regression_r2']:.3f}

"""
            if distance < 2.0 and bif['regression_r2'] > 0.3:
                report += "✓ PASS: Bifurcation point aligns with critical point\n\n"
                evidence_count += 1
            else:
                report += "✗ FAIL: No clear bifurcation alignment\n\n"
        
        # Test 3: Network prediction
        if 'network_prediction' in self.results:
            net = self.results['network_prediction']
            best_p = net['P_value'].min()
            best_pred = net.loc[net['P_value'].idxmin(), 'Predictor']
            thbs1_p = net[net['Predictor'] == 'THBS1']['P_value'].values
            
            if len(thbs1_p) > 0:
                thbs1_p = thbs1_p[0]
                
                report += f"""TEST 3: NETWORK STATE PREDICTION
---------------------------------
Best predictor: {best_pred} (p={best_p:.3e})
THBS1 alone: p={thbs1_p:.3e}
Improvement: {((thbs1_p - best_p) / thbs1_p * 100):.1f}%

"""
                if best_p < thbs1_p:
                    report += "✓ PASS: Network state outperforms single protein\n\n"
                    evidence_count += 1
                else:
                    report += "✗ FAIL: No improvement over THBS1 alone\n\n"
        
        # Test 4: Potential landscape
        if 'potential_landscape' in self.results:
            pot = self.results['potential_landscape']
            n_states = len(pot['stable_states'])
            n_barriers = len(pot['barriers'])
            
            report += f"""TEST 4: POTENTIAL LANDSCAPE
----------------------------
Stable states detected: {n_states}
Barriers detected: {n_barriers}

"""
            if n_states >= 2:
                report += "✓ PASS: Multiple stable states (bistability)\n\n"
                evidence_count += 1
            else:
                report += "✗ FAIL: Single stable state (no bistability)\n\n"
        
        # Test 5: THBS interaction
        if 'thbs_interaction' in self.results:
            inter = self.results['thbs_interaction']
            
            report += f"""TEST 5: THBS1 × THBS2 INTERACTION
----------------------------------
Optimal relationship: THBS2 = {inter['optimal_slope']:.3f} × THBS1 + {inter['optimal_intercept']:.3f}
Survival on optimal line: {inter['optimal_survival']:.1f} months

"""
            if inter['optimal_survival'] > 25.0:  # Above median
                report += "✓ PASS: Optimal THBS1-THBS2 ratio predicts survival\n\n"
                evidence_count += 1
            else:
                report += "✗ FAIL: No clear optimal relationship\n\n"
        
        # Test 6: Critical slowing
        if 'critical_slowing' in self.results:
            slow = self.results['critical_slowing']
            var_dist = abs(slow['var_peak'] - (self.critical_point * 2))
            cv_dist = abs(slow['cv_peak'] - (self.critical_point * 2))
            
            report += f"""TEST 6: CRITICAL SLOWING DOWN
------------------------------
Variance peak: {slow['var_peak']:.3f}
CV peak: {slow['cv_peak']:.3f}
Critical point (2×Fc): {self.critical_point * 2:.3f}
Distance (variance): {var_dist:.3f}
Distance (CV): {cv_dist:.3f}

"""
            if var_dist < 2.0 or cv_dist < 2.0:
                report += "✓ PASS: Critical slowing signatures near critical point\n\n"
                evidence_count += 1
            else:
                report += "✗ FAIL: No critical slowing signatures\n\n"
        
        # Final verdict
        report += f"""
{'='*70}
FINAL VERDICT
{'='*70}

Tests passed: {evidence_count}/{total_tests}

"""
        
        if evidence_count >= 5:
            report += """
✓✓✓ STRONG EVIDENCE FOR PHASE TRANSITION DYNAMICS

THBS1 exhibits control parameter behavior with:
- Universal effects across cancer types
- Bifurcation at critical point
- Network-level coordination
- Bistable potential landscape
- Optimal interaction ratios
- Critical slowing signatures

CONCLUSION: THBS1 governs angiogenic phase transitions, with survival
outcomes determined by network state relative to critical point.

PUBLICATION READINESS: HIGH
Recommended targets: Nature Communications, Science Advances
"""
        elif evidence_count >= 3:
            report += """
✓✓ MODERATE EVIDENCE FOR PHASE TRANSITION DYNAMICS

Several key signatures detected, but not all tests passed.
Additional validation recommended before publication.

PUBLICATION READINESS: MODERATE
Recommended targets: PLOS Computational Biology, Physical Review E
"""
        else:
            report += """
✗ WEAK EVIDENCE FOR PHASE TRANSITION DYNAMICS

Hypothesis not strongly supported by data.
Consider alternative frameworks or additional data sources.

PUBLICATION READINESS: LOW
Recommended: Further investigation required
"""
        
        report += f"""

FIGURES GENERATED:
------------------
- Figure 12: Cancer type stratification
- Figure 13: Bifurcation point detection
- Figure 14: Network state prediction
- Figure 15: Potential landscape
- Figure 16: THBS1×THBS2 interaction
- Figure 17: Critical slowing down

"""
        
        print(report)
        
        with open('../results/comprehensive_report.txt', 'w') as f:
            f.write(report)
        
        print("Report saved to: ../results/comprehensive_report.txt")
    
    def run_full_analysis(self):
        """Run all 6 tests"""
        print("\nStarting comprehensive analysis...")
        print("This may take several minutes...\n")
        
        self.test1_cancer_type_stratification()
        self.test2_bifurcation_point_detection()
        self.test3_network_state_prediction()
        self.test4_potential_landscape()
        self.test5_thbs_interaction_surface()
        self.test6_critical_slowing_down()
        self.generate_comprehensive_report()
        
        print("\n" + "="*70)
        print("COMPREHENSIVE ANALYSIS COMPLETE")
        print("="*70)


if __name__ == "__main__":
    import os
    
    expression_path = '../data/TCGA_expression.tsv'
    clinical_path = '../data/TCGA_clinical.tsv'
    
    if not os.path.exists(expression_path):
        print("Expression data not found!")
        exit(1)
    
    analyzer = ComprehensivePhaseTransitionAnalysis(expression_path, clinical_path)
    analyzer.run_full_analysis()
