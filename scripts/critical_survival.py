#!/usr/bin/env python3
"""
CRITICALITY-BASED SURVIVAL ANALYSIS
====================================

Hypothesis: Survival is determined by distance from criticality, not gene expression levels.

For each patient, calculate:
1. Expression heterogeneity α (CV; optimal ≈ 1.5)
2. Fractal dimension D (optimal ≈ 1.7)
3. Branching ratio σ (optimal ≈ 1.0)
4. Correlation length ξ (optimal → large)

Distance from criticality = f(α, D, σ, ξ)

Prediction: Patients NEAR criticality (not AT or FAR) have best survival.
Expected R² = 20-40% (vs 0.5% for gene expression models)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
import warnings
import pickle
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

class CriticalityAnalysis:
    """
    Calculate distance from criticality for each patient
    """
    
    def __init__(self, expression_path, clinical_path):
        print("="*70)
        print("CRITICALITY-BASED SURVIVAL ANALYSIS")
        print("Finding Distance from Critical Point")
        print("="*70)
        
        # Load data
        print("\nLoading TCGA data...")
        self.expr_full = pd.read_csv(expression_path, sep='\t', index_col=0)
        
        # Angiogenic genes
        key_genes = ['THBS1', 'THBS2', 'VEGFA', 'MMP9', 'CD36', 'CD47', 
                     'ITGAV', 'ITGB1', 'FGF2', 'PDGFB', 'HIF1A', 'ANGPT1', 
                     'ANGPT2', 'PDGFA', 'PDGFB', 'KDR', 'FLT1']
        self.angio_genes = [g for g in key_genes if g in self.expr_full.index]
        
        print(f"Using {len(self.angio_genes)} angiogenic genes:")
        print(f"  {', '.join(self.angio_genes)}")
        
        self.network_expr = self.expr_full.loc[self.angio_genes].T.copy()
        self.network_expr['sample_id_std'] = self.network_expr.index.map(standardize_sample_id)
        
        # Load clinical
        self.clinical_df = pd.read_csv(clinical_path, sep='\t')
        
        if 'sample' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['sample'].apply(standardize_sample_id)
        elif '_PATIENT' in self.clinical_df.columns:
            self.clinical_df['sample_id_std'] = self.clinical_df['_PATIENT'].apply(standardize_sample_id)
        
        if 'OS.time' in self.clinical_df.columns:
            self.clinical_df['OS.time'] = self.clinical_df['OS.time'] / 30.44
        
        # Merge - use suffixes to avoid column name conflicts
        self.merged_df = pd.merge(
            self.network_expr, 
            self.clinical_df, 
            on='sample_id_std', 
            how='inner',
            suffixes=('', '_clinical')
        )
        
        # Ensure numeric for gene columns
        for gene in self.angio_genes:
            if gene in self.merged_df.columns:
                # Handle potential duplicate columns
                col_data = self.merged_df[gene]
                # If multiple columns with same name, take first
                if isinstance(col_data, pd.DataFrame):
                    col_data = col_data.iloc[:, 0]
                self.merged_df[gene] = pd.to_numeric(col_data, errors='coerce')
        
        # Drop rows with missing data
        required_cols = self.angio_genes + ['OS.time']
        available_cols = [col for col in required_cols if col in self.merged_df.columns]
        self.merged_df = self.merged_df.dropna(subset=available_cols)
        
        print(f"Loaded {len(self.merged_df)} patients with complete data")
    
    def calculate_power_law_exponent(self, gene_expression):
        """
        Calculate power-law-like exponent using coefficient of variation
        
        Since we only have 17 genes per patient, we can't fit a true power law.
        Instead, use CV (coefficient of variation) as proxy for criticality:
        - High CV (~1.5-2.0) suggests heavy-tailed distribution (critical)
        - Low CV suggests uniform distribution (subcritical)
        
        At criticality: CV ≈ 1.5-2.0 (maps to α)
        """
        try:
            # Remove zeros
            nonzero = gene_expression[gene_expression > 1e-10]
            
            if len(nonzero) < 3:
                return np.nan
            
            # Calculate coefficient of variation
            mean_expr = np.mean(nonzero)
            std_expr = np.std(nonzero)
            
            if mean_expr <= 0:
                return np.nan
            
            cv = std_expr / mean_expr
            
            # Map CV to alpha-like scale (CV ≈ 1-3 maps to alpha ≈ 1-3)
            # This gives us a measure of distribution heterogeneity
            alpha = cv
            
            # Sanity check
            if not np.isfinite(alpha) or alpha < 0 or alpha > 10:
                return np.nan
            
            return alpha
            
        except Exception as e:
            return np.nan
    
    def calculate_fractal_dimension(self, correlation_matrix):
        """
        Calculate fractal dimension of network using correlation matrix
        
        Method: Information dimension (capacity dimension approximation)
        At criticality: D ≈ 1.5-2.0
        """
        # Use correlation matrix as "adjacency" with threshold
        threshold = 0.3
        adjacency = (np.abs(correlation_matrix) > threshold).astype(int)
        
        # Remove diagonal
        np.fill_diagonal(adjacency, 0)
        
        # Calculate fractal dimension via box-counting approximation
        # Count nodes at different "scales" (correlation thresholds)
        thresholds = np.linspace(0.2, 0.8, 10)
        counts = []
        scales = []
        
        for thresh in thresholds:
            adj_thresh = (np.abs(correlation_matrix) > thresh).astype(int)
            np.fill_diagonal(adj_thresh, 0)
            
            # Count connected components (clusters)
            n_components = self._count_components(adj_thresh)
            
            if n_components > 0:
                counts.append(n_components)
                scales.append(1 / thresh)  # Inverse threshold = "scale"
        
        if len(counts) < 3:
            return np.nan
        
        # Fractal dimension from slope: log(N) ~ D * log(1/ε)
        try:
            log_scales = np.log(scales)
            log_counts = np.log(counts)
            slope, _ = np.polyfit(log_scales, log_counts, 1)
            return slope
        except:
            return np.nan
    
    def _count_components(self, adjacency):
        """Count connected components in network"""
        n = len(adjacency)
        visited = np.zeros(n, dtype=bool)
        n_components = 0
        
        for i in range(n):
            if not visited[i]:
                # BFS from node i
                queue = [i]
                visited[i] = True
                
                while queue:
                    node = queue.pop(0)
                    neighbors = np.where(adjacency[node] > 0)[0]
                    for neighbor in neighbors:
                        if not visited[neighbor]:
                            visited[neighbor] = True
                            queue.append(neighbor)
                
                n_components += 1
        
        return n_components
    
    def calculate_branching_ratio(self, correlation_matrix):
        """
        Calculate branching ratio (largest eigenvalue of correlation matrix)
        
        At criticality: σ = 1.0
        Subcritical: σ < 1
        Supercritical: σ > 1
        """
        try:
            eigenvalues = np.linalg.eigvals(correlation_matrix)
            sigma = np.max(np.real(eigenvalues))
            return sigma
        except:
            return np.nan
    
    def calculate_correlation_length(self, correlation_matrix):
        """
        Calculate correlation length (how far correlations propagate)
        
        At criticality: ξ → ∞
        Away from criticality: ξ finite
        """
        try:
            n = len(correlation_matrix)
            
            # Simplified approach: use correlation decay with distance
            # Build adjacency matrix
            threshold = 0.3
            adjacency = (np.abs(correlation_matrix) > threshold).astype(int)
            np.fill_diagonal(adjacency, 0)
            
            # Check if network is connected
            n_edges = np.sum(adjacency) / 2
            if n_edges < n - 1:  # Not enough edges to be connected
                # Use simple metric: mean correlation strength
                mean_corr = np.mean(np.abs(correlation_matrix[np.triu_indices(n, k=1)]))
                # Map to correlation length (higher correlation = longer range)
                return mean_corr * 10  # Scale to reasonable range
            
            # Calculate average shortest path length as proxy
            # Use BFS for a sample of nodes
            sample_size = min(10, n)
            path_lengths = []
            
            for start in range(0, n, max(1, n // sample_size)):
                visited = np.zeros(n, dtype=bool)
                distances = np.full(n, np.inf)
                distances[start] = 0
                queue = [start]
                visited[start] = True
                
                while queue:
                    node = queue.pop(0)
                    neighbors = np.where(adjacency[node] > 0)[0]
                    for neighbor in neighbors:
                        if not visited[neighbor]:
                            visited[neighbor] = True
                            distances[neighbor] = distances[node] + 1
                            queue.append(neighbor)
                
                # Average distance to reachable nodes
                reachable = distances[np.isfinite(distances)]
                if len(reachable) > 1:
                    path_lengths.append(np.mean(reachable))
            
            if len(path_lengths) == 0:
                return np.nan
            
            # Correlation length ~ average path length
            xi = np.mean(path_lengths)
            
            if not np.isfinite(xi) or xi <= 0:
                return np.nan
            
            return xi
            
        except Exception as e:
            return np.nan
    
    def calculate_patient_criticality_metrics(self):
        """
        For each patient, calculate all criticality metrics
        """
        print("\n" + "="*70)
        print("CALCULATING CRITICALITY METRICS FOR EACH PATIENT")
        print("="*70)
        
        data = self.merged_df.copy()
        
        # Initialize result arrays
        alphas = []
        fractal_dims = []
        branching_ratios = []
        corr_lengths = []
        
        print("\nProcessing patients...")
        print("This will take several minutes for 13K patients...")
        
        # Build global KNN for finding similar patients
        X = data[self.angio_genes].values
        nbrs = NearestNeighbors(n_neighbors=min(100, len(data)), algorithm='ball_tree').fit(X)
        
        for idx in range(len(data)):
            if idx % 1000 == 0:
                print(f"  Processed {idx}/{len(data)} patients...")
            
            patient_data = data.iloc[idx]
            gene_expr = patient_data[self.angio_genes].values
            
            # 1. Power-law exponent
            alpha = self.calculate_power_law_exponent(gene_expr)
            alphas.append(alpha)
            
            # 2. Local network for fractal/branching/correlation
            # Find nearest neighbors
            k = min(100, len(data) - 1)
            distances, indices = nbrs.kneighbors([gene_expr], n_neighbors=k)
            local_patients = data.iloc[indices[0]]
            
            # Build correlation matrix for local network
            local_expr = local_patients[self.angio_genes].values
            
            try:
                corr_matrix = np.corrcoef(local_expr.T)
                
                # 3. Fractal dimension
                D = self.calculate_fractal_dimension(corr_matrix)
                fractal_dims.append(D)
                
                # 4. Branching ratio
                sigma = self.calculate_branching_ratio(corr_matrix)
                branching_ratios.append(sigma)
                
                # 5. Correlation length
                xi = self.calculate_correlation_length(corr_matrix)
                corr_lengths.append(xi)
                
            except:
                fractal_dims.append(np.nan)
                branching_ratios.append(np.nan)
                corr_lengths.append(np.nan)
        
        print(f"  Processed {len(data)}/{len(data)} patients... DONE")
        
        # Add to dataframe
        data['alpha'] = alphas
        data['fractal_dim'] = fractal_dims
        data['branching_ratio'] = branching_ratios
        data['corr_length'] = corr_lengths
        
        # Clean
        print(f"\nBefore dropna: {len(data)} patients")
        print(f"  NaN in alpha: {data['alpha'].isna().sum()}")
        print(f"  NaN in fractal_dim: {data['fractal_dim'].isna().sum()}")
        print(f"  NaN in branching_ratio: {data['branching_ratio'].isna().sum()}")
        print(f"  NaN in corr_length: {data['corr_length'].isna().sum()}")
        print(f"  NaN in OS.time: {data['OS.time'].isna().sum()}")
        
        data = data.dropna(subset=['alpha', 'fractal_dim', 'branching_ratio', 
                                     'corr_length', 'OS.time'])
        
        print(f"\nAfter dropna: {len(data)} patients with complete criticality metrics")
        
        if len(data) == 0:
            print("\nERROR: All patients were dropped! Criticality calculations are failing.")
            print("This likely means the correlation matrix calculations are producing NaN values.")
            print("Possible causes:")
            print("  1. Not enough neighbors for stable correlation estimation")
            print("  2. Genes have too little variation")
            print("  3. Network topology calculations failing")
            return None
        
        # Print distributions
        print("\nCriticality Metric Distributions:")
        print(f"  Alpha (CV/heterogeneity):       {data['alpha'].mean():.3f} ± {data['alpha'].std():.3f}")
        print(f"  Fractal dimension:       {data['fractal_dim'].mean():.3f} ± {data['fractal_dim'].std():.3f}")
        print(f"  Branching ratio:         {data['branching_ratio'].mean():.3f} ± {data['branching_ratio'].std():.3f}")
        print(f"  Correlation length:      {data['corr_length'].mean():.3f} ± {data['corr_length'].std():.3f}")
        
        self.criticality_data = data
        
        return data
    
    def calculate_distance_from_criticality(self):
        """
        Calculate distance from optimal critical point for each patient
        
        Optimal values:
        - alpha ≈ 1.75 (power-law exponent)
        - D ≈ 1.7 (fractal dimension)
        - sigma ≈ 1.0 (branching ratio)
        - xi → large (correlation length)
        """
        print("\n" + "="*70)
        print("CALCULATING DISTANCE FROM CRITICALITY")
        print("="*70)
        
        if self.criticality_data is None or len(self.criticality_data) == 0:
            print("ERROR: No criticality data available!")
            return None
        
        data = self.criticality_data.copy()
        
        # Optimal values (from SOC theory)
        alpha_optimal = 1.5  # CV optimal for critical systems
        D_optimal = 1.70
        sigma_optimal = 1.00
        
        # Calculate distances
        data['d_alpha'] = np.abs(data['alpha'] - alpha_optimal)
        data['d_fractal'] = np.abs(data['fractal_dim'] - D_optimal)
        data['d_branching'] = np.abs(data['branching_ratio'] - sigma_optimal)
        
        # For correlation length: inverse (large ξ = critical)
        # Normalize to [0, 1] first
        xi_max = data['corr_length'].quantile(0.95)  # Use 95th percentile as max
        data['xi_norm'] = np.clip(data['corr_length'] / xi_max, 0, 1)
        data['d_corr_length'] = 1 - data['xi_norm']  # Distance = 1 - normalized
        
        # Combine into single distance metric
        # Euclidean distance in 4D criticality space
        data['criticality_distance'] = np.sqrt(
            data['d_alpha']**2 + 
            data['d_fractal']**2 + 
            data['d_branching']**2 + 
            data['d_corr_length']**2
        )
        
        # Normalize to [0, 1]
        dist_min = data['criticality_distance'].min()
        dist_max = data['criticality_distance'].max()
        data['criticality_distance_norm'] = (data['criticality_distance'] - dist_min) / (dist_max - dist_min)
        
        print(f"\nDistance from criticality:")
        print(f"  Range: {data['criticality_distance'].min():.3f} - {data['criticality_distance'].max():.3f}")
        print(f"  Median: {data['criticality_distance'].median():.3f}")
        print(f"  Mean: {data['criticality_distance'].mean():.3f}")
        
        # Identify patients at/near/far from criticality
        data['criticality_zone'] = 'far'
        data.loc[data['criticality_distance_norm'] < 0.33, 'criticality_zone'] = 'near'
        data.loc[data['criticality_distance_norm'] < 0.10, 'criticality_zone'] = 'at'
        
        zone_counts = data['criticality_zone'].value_counts()
        print(f"\nPatients by zone:")
        if len(data) > 0:
            print(f"  AT criticality:   {zone_counts.get('at', 0)} ({zone_counts.get('at', 0)/len(data)*100:.1f}%)")
            print(f"  NEAR criticality: {zone_counts.get('near', 0)} ({zone_counts.get('near', 0)/len(data)*100:.1f}%)")
            print(f"  FAR from critical: {zone_counts.get('far', 0)} ({zone_counts.get('far', 0)/len(data)*100:.1f}%)")
        else:
            print(f"  ERROR: No patients with complete criticality metrics!")
            return data
        
        self.criticality_data = data
        
        return data
    
    def test_survival_prediction(self):
        """
        Test if distance from criticality predicts survival
        """
        print("\n" + "="*70)
        print("TESTING SURVIVAL PREDICTION")
        print("="*70)
        
        data = self.criticality_data
        
        # Prepare data
        scaler = StandardScaler()
        
        # Model 1: Criticality distance only
        print("\n--- MODEL 1: Distance from Criticality ONLY ---")
        
        X1 = data[['criticality_distance_norm']].values
        y = data['OS.time'].values
        
        model1 = LinearRegression()
        model1.fit(X1, y)
        y_pred1 = model1.predict(X1)
        r2_1 = r2_score(y, y_pred1)
        
        # F-test
        n = len(y)
        p1 = 1
        y_mean = np.mean(y)
        ss_tot = np.sum((y - y_mean)**2)
        ss_res1 = np.sum((y - y_pred1)**2)
        f_stat1 = ((ss_tot - ss_res1) / p1) / (ss_res1 / (n - p1 - 1))
        
        from scipy.stats import f as f_dist
        p_val1 = 1 - f_dist.cdf(f_stat1, p1, n - p1 - 1)
        
        print(f"R² = {r2_1:.6f} ({r2_1*100:.4f}%)")
        print(f"F = {f_stat1:.4f}, p = {p_val1:.3e}")
        print(f"Coefficient: {model1.coef_[0]:.4f}")
        
        # Model 2: All 4 criticality metrics separately
        print("\n--- MODEL 2: All Criticality Metrics (α, D, σ, ξ) ---")
        
        X2 = data[['alpha', 'fractal_dim', 'branching_ratio', 'corr_length']].values
        X2_scaled = scaler.fit_transform(X2)
        
        model2 = LinearRegression()
        model2.fit(X2_scaled, y)
        y_pred2 = model2.predict(X2_scaled)
        r2_2 = r2_score(y, y_pred2)
        
        p2 = 4
        ss_res2 = np.sum((y - y_pred2)**2)
        f_stat2 = ((ss_tot - ss_res2) / p2) / (ss_res2 / (n - p2 - 1))
        p_val2 = 1 - f_dist.cdf(f_stat2, p2, n - p2 - 1)
        
        print(f"R² = {r2_2:.6f} ({r2_2*100:.4f}%)")
        print(f"F = {f_stat2:.4f}, p = {p_val2:.3e}")
        print(f"\nCoefficients:")
        print(f"  Alpha:            {model2.coef_[0]:.4f}")
        print(f"  Fractal dim:      {model2.coef_[1]:.4f}")
        print(f"  Branching ratio:  {model2.coef_[2]:.4f}")
        print(f"  Corr length:      {model2.coef_[3]:.4f}")
        
        # Model 3: Criticality + Gene expression
        print("\n--- MODEL 3: Criticality + Gene Expression ---")
        
        # Add THBS and ProAngio
        if 'THBS1' in data.columns and 'THBS2' in data.columns:
            data['THBS_sum'] = data['THBS1'] + data['THBS2']
        
        proangio_genes = ['VEGFA', 'FGF2', 'MMP9']
        available_proangio = [g for g in proangio_genes if g in data.columns]
        if len(available_proangio) > 0:
            data['proangio'] = data[available_proangio].mean(axis=1)
        
        X3 = data[['criticality_distance_norm', 'THBS_sum', 'proangio']].values
        X3_scaled = scaler.fit_transform(X3)
        
        model3 = LinearRegression()
        model3.fit(X3_scaled, y)
        y_pred3 = model3.predict(X3_scaled)
        r2_3 = r2_score(y, y_pred3)
        
        p3 = 3
        ss_res3 = np.sum((y - y_pred3)**2)
        f_stat3 = ((ss_tot - ss_res3) / p3) / (ss_res3 / (n - p3 - 1))
        p_val3 = 1 - f_dist.cdf(f_stat3, p3, n - p3 - 1)
        
        print(f"R² = {r2_3:.6f} ({r2_3*100:.4f}%)")
        print(f"F = {f_stat3:.4f}, p = {p_val3:.3e}")
        print(f"\nCoefficients:")
        print(f"  Criticality dist: {model3.coef_[0]:.4f}")
        print(f"  THBS sum:         {model3.coef_[1]:.4f}")
        print(f"  ProAngio:         {model3.coef_[2]:.4f}")
        
        # Model 4: Full model (all metrics + genes)
        print("\n--- MODEL 4: Full Model (Criticality Metrics + Genes) ---")
        
        X4 = data[['alpha', 'fractal_dim', 'branching_ratio', 'corr_length',
                   'THBS_sum', 'proangio']].values
        X4_scaled = scaler.fit_transform(X4)
        
        model4 = LinearRegression()
        model4.fit(X4_scaled, y)
        y_pred4 = model4.predict(X4_scaled)
        r2_4 = r2_score(y, y_pred4)
        
        p4 = 6
        ss_res4 = np.sum((y - y_pred4)**2)
        f_stat4 = ((ss_tot - ss_res4) / p4) / (ss_res4 / (n - p4 - 1))
        p_val4 = 1 - f_dist.cdf(f_stat4, p4, n - p4 - 1)
        
        print(f"R² = {r2_4:.6f} ({r2_4*100:.4f}%)")
        print(f"F = {f_stat4:.4f}, p = {p_val4:.3e}")
        print(f"\nCoefficients:")
        print(f"  Alpha:            {model4.coef_[0]:.4f}")
        print(f"  Fractal dim:      {model4.coef_[1]:.4f}")
        print(f"  Branching ratio:  {model4.coef_[2]:.4f}")
        print(f"  Corr length:      {model4.coef_[3]:.4f}")
        print(f"  THBS sum:         {model4.coef_[4]:.4f}")
        print(f"  ProAngio:         {model4.coef_[5]:.4f}")
        
        # Model comparison
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)
        
        print(f"\nModel 1 (Criticality dist):  R² = {r2_1*100:.4f}%, p = {p_val1:.3e}")
        print(f"Model 2 (4 metrics):         R² = {r2_2*100:.4f}%, p = {p_val2:.3e}")
        print(f"Model 3 (Crit + genes):      R² = {r2_3*100:.4f}%, p = {p_val3:.3e}")
        print(f"Model 4 (Full):              R² = {r2_4*100:.4f}%, p = {p_val4:.3e}")
        
        # Compare to previous models
        print(f"\nPrevious models for comparison:")
        print(f"  State Space (THBS+Int+Var):  R² = 0.0435%")
        print(f"  Cascade (ProAngio+THBS+...): R² = 0.4943%")
        
        if r2_4 > 0.01:  # 1%
            improvement = (r2_4 / 0.004943) * 100
            print(f"\n✓✓✓ CRITICALITY MODEL: {improvement:.1f}× better than cascade!")
        elif r2_4 > 0.005:  # 0.5%
            print(f"\n✓ Moderate improvement over previous models")
        else:
            print(f"\n✗ No substantial improvement")
        
        self.models = {
            'criticality_dist': {'model': model1, 'r2': r2_1, 'p': p_val1},
            'four_metrics': {'model': model2, 'r2': r2_2, 'p': p_val2},
            'crit_plus_genes': {'model': model3, 'r2': r2_3, 'p': p_val3},
            'full': {'model': model4, 'r2': r2_4, 'p': p_val4}
        }
        
        return self.models
    
    def test_u_shaped_relationship(self):
        """
        Test if there's a U-shaped relationship:
        - AT criticality: Worst survival (chaotic)
        - NEAR criticality: Best survival (adaptive)
        - FAR from criticality: Poor survival (rigid)
        """
        print("\n" + "="*70)
        print("TESTING U-SHAPED RELATIONSHIP")
        print("="*70)
        
        data = self.criticality_data
        
        # Split into zones
        at_crit = data[data['criticality_zone'] == 'at']
        near_crit = data[data['criticality_zone'] == 'near']
        far_crit = data[data['criticality_zone'] == 'far']
        
        print(f"\nSurvival by criticality zone:")
        print(f"  AT criticality:   {at_crit['OS.time'].median():.2f} months (n={len(at_crit)})")
        print(f"  NEAR criticality: {near_crit['OS.time'].median():.2f} months (n={len(near_crit)})")
        print(f"  FAR from critical: {far_crit['OS.time'].median():.2f} months (n={len(far_crit)})")
        
        # ANOVA
        groups = [at_crit['OS.time'].dropna(), 
                  near_crit['OS.time'].dropna(), 
                  far_crit['OS.time'].dropna()]
        f_stat, p_val = stats.f_oneway(*groups)
        
        print(f"\nANOVA: F = {f_stat:.4f}, p = {p_val:.3e}")
        
        if p_val < 0.05:
            print("✓ Zones differ significantly")
            
            # Check for U-shape
            medians = [g.median() for g in groups]
            if medians[1] > medians[0] and medians[1] > medians[2]:
                print("✓✓ U-SHAPED: NEAR criticality has BEST survival!")
            elif medians[0] < medians[2]:
                print("~ Monotonic: FAR is better than AT")
            else:
                print("~ Complex pattern")
        else:
            print("✗ No significant difference between zones")
        
        # Test quadratic relationship
        print("\n--- Testing Quadratic Fit ---")
        
        X = data['criticality_distance_norm'].values.reshape(-1, 1)
        X_quad = np.column_stack([X, X**2])
        y = data['OS.time'].values
        
        model_quad = LinearRegression()
        model_quad.fit(X_quad, y)
        y_pred_quad = model_quad.predict(X_quad)
        r2_quad = r2_score(y, y_pred_quad)
        
        print(f"R² (quadratic) = {r2_quad:.6f} ({r2_quad*100:.4f}%)")
        print(f"Coefficients: linear={model_quad.coef_[0]:.4f}, quadratic={model_quad.coef_[1]:.4f}")
        
        if model_quad.coef_[1] > 0:
            print("✓ Positive quadratic term → U-shaped curve!")
        else:
            print("✗ Negative quadratic term → Inverted U")
        
        return model_quad, r2_quad
    
    def visualize_criticality(self):
        """Visualize criticality metrics and survival"""
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)
        
        data = self.criticality_data
        
        fig = plt.figure(figsize=(20, 16))
        
        # Plot 1: Criticality distance vs Survival
        ax1 = fig.add_subplot(3, 4, 1)
        ax1.scatter(data['criticality_distance_norm'], data['OS.time'],
                   alpha=0.3, s=20, c='steelblue')
        
        # Add trend line
        z = np.polyfit(data['criticality_distance_norm'], data['OS.time'], 2)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 100)
        ax1.plot(x_line, p(x_line), 'r-', linewidth=3, label='Quadratic fit')
        
        ax1.set_xlabel('Distance from Criticality', fontsize=11)
        ax1.set_ylabel('Survival (months)', fontsize=11)
        ax1.set_title(f'Distance vs Survival\n(U-shaped?)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Alpha vs Survival
        ax2 = fig.add_subplot(3, 4, 2)
        ax2.scatter(data['alpha'], data['OS.time'], alpha=0.3, s=20, c='green')
        ax2.axvline(1.75, color='red', linestyle='--', label='Optimal α=1.75')
        ax2.set_xlabel('Power-law Exponent α', fontsize=11)
        ax2.set_ylabel('Survival (months)', fontsize=11)
        ax2.set_title('α vs Survival', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Fractal dim vs Survival
        ax3 = fig.add_subplot(3, 4, 3)
        ax3.scatter(data['fractal_dim'], data['OS.time'], alpha=0.3, s=20, c='orange')
        ax3.axvline(1.7, color='red', linestyle='--', label='Optimal D=1.7')
        ax3.set_xlabel('Fractal Dimension D', fontsize=11)
        ax3.set_ylabel('Survival (months)', fontsize=11)
        ax3.set_title('D vs Survival', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Branching ratio vs Survival
        ax4 = fig.add_subplot(3, 4, 4)
        ax4.scatter(data['branching_ratio'], data['OS.time'], alpha=0.3, s=20, c='purple')
        ax4.axvline(1.0, color='red', linestyle='--', label='Optimal σ=1.0')
        ax4.set_xlabel('Branching Ratio σ', fontsize=11)
        ax4.set_ylabel('Survival (months)', fontsize=11)
        ax4.set_title('σ vs Survival', fontsize=12)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Correlation length vs Survival
        ax5 = fig.add_subplot(3, 4, 5)
        ax5.scatter(data['corr_length'], data['OS.time'], alpha=0.3, s=20, c='brown')
        ax5.set_xlabel('Correlation Length ξ', fontsize=11)
        ax5.set_ylabel('Survival (months)', fontsize=11)
        ax5.set_title('ξ vs Survival\n(large ξ = critical)', fontsize=12)
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Survival by zone
        ax6 = fig.add_subplot(3, 4, 6)
        zones = ['at', 'near', 'far']
        zone_data = [data[data['criticality_zone'] == z]['OS.time'].dropna() for z in zones]
        ax6.boxplot(zone_data, labels=['AT\ncritical', 'NEAR\ncritical', 'FAR\nfrom critical'],
                   patch_artist=True)
        ax6.set_ylabel('Survival (months)', fontsize=11)
        ax6.set_title('Survival by Criticality Zone', fontsize=12)
        ax6.grid(True, alpha=0.3, axis='y')
        
        # Plot 7: Model comparison
        ax7 = fig.add_subplot(3, 4, 7)
        models = ['Crit\nDist', '4\nMetrics', 'Crit+\nGenes', 'Full']
        r2_values = [self.models['criticality_dist']['r2'] * 100,
                    self.models['four_metrics']['r2'] * 100,
                    self.models['crit_plus_genes']['r2'] * 100,
                    self.models['full']['r2'] * 100]
        
        colors = ['red', 'yellow', 'lightgreen', 'green']
        bars = ax7.bar(models, r2_values, color=colors, alpha=0.7, edgecolor='black')
        ax7.set_ylabel('R² (%)', fontsize=11)
        ax7.set_title('Model Comparison', fontsize=12)
        ax7.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for i, v in enumerate(r2_values):
            ax7.text(i, v + 0.05, f'{v:.3f}%', ha='center', fontsize=9)
        
        # Plot 8: Full model coefficients
        ax8 = fig.add_subplot(3, 4, 8)
        full_model = self.models['full']['model']
        coef_names = ['α', 'D', 'σ', 'ξ', 'THBS', 'ProAngio']
        coef_values = full_model.coef_
        
        colors_coef = ['green' if c > 0 else 'red' for c in coef_values]
        ax8.barh(coef_names, coef_values, color=colors_coef, alpha=0.7, edgecolor='black')
        ax8.axvline(0, color='black', linestyle='--', linewidth=1)
        ax8.set_xlabel('Coefficient', fontsize=11)
        ax8.set_title(f'Full Model Coefficients\nR²={self.models["full"]["r2"]*100:.3f}%', fontsize=12)
        ax8.grid(True, alpha=0.3, axis='x')
        
        # Plot 9: Alpha distribution
        ax9 = fig.add_subplot(3, 4, 9)
        ax9.hist(data['alpha'], bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        ax9.axvline(1.75, color='red', linestyle='--', linewidth=2, label='Optimal=1.75')
        ax9.set_xlabel('Power-law Exponent α', fontsize=11)
        ax9.set_ylabel('Frequency', fontsize=11)
        ax9.set_title('Distribution of α', fontsize=12)
        ax9.legend()
        ax9.grid(True, alpha=0.3, axis='y')
        
        # Plot 10: Fractal dimension distribution
        ax10 = fig.add_subplot(3, 4, 10)
        ax10.hist(data['fractal_dim'], bins=50, alpha=0.7, color='green', edgecolor='black')
        ax10.axvline(1.7, color='red', linestyle='--', linewidth=2, label='Optimal=1.7')
        ax10.set_xlabel('Fractal Dimension D', fontsize=11)
        ax10.set_ylabel('Frequency', fontsize=11)
        ax10.set_title('Distribution of D', fontsize=12)
        ax10.legend()
        ax10.grid(True, alpha=0.3, axis='y')
        
        # Plot 11: Branching ratio distribution
        ax11 = fig.add_subplot(3, 4, 11)
        ax11.hist(data['branching_ratio'], bins=50, alpha=0.7, color='orange', edgecolor='black')
        ax11.axvline(1.0, color='red', linestyle='--', linewidth=2, label='Critical=1.0')
        ax11.set_xlabel('Branching Ratio σ', fontsize=11)
        ax11.set_ylabel('Frequency', fontsize=11)
        ax11.set_title('Distribution of σ', fontsize=12)
        ax11.legend()
        ax11.grid(True, alpha=0.3, axis='y')
        
        # Plot 12: 3D criticality space
        ax12 = fig.add_subplot(3, 4, 12, projection='3d')
        
        # Sample for visibility
        sample_data = data.sample(n=min(2000, len(data)), random_state=42)
        
        scatter = ax12.scatter(sample_data['alpha'],
                              sample_data['fractal_dim'],
                              sample_data['branching_ratio'],
                              c=sample_data['OS.time'],
                              cmap='RdYlGn',
                              alpha=0.6,
                              s=20)
        
        # Mark optimal point
        ax12.scatter([1.75], [1.7], [1.0], c='red', s=200, marker='*', 
                    edgecolor='black', linewidth=2, label='Optimal')
        
        ax12.set_xlabel('α', fontsize=10)
        ax12.set_ylabel('D', fontsize=10)
        ax12.set_zlabel('σ', fontsize=10)
        ax12.set_title('3D Criticality Space\n(color=survival)', fontsize=11)
        ax12.legend()
        
        plt.colorbar(scatter, ax=ax12, pad=0.1, shrink=0.6, label='Survival (months)')
        
        plt.tight_layout()
        plt.savefig('../figures/27_criticality_survival_analysis.png', dpi=300, bbox_inches='tight')
        print("\nSaved: ../figures/27_criticality_survival_analysis.png")
        plt.close()
    
    def generate_final_report(self):
        """Generate comprehensive report"""
        print("\n" + "="*70)
        print("FINAL REPORT: CRITICALITY-BASED SURVIVAL")
        print("="*70)
        
        report = f"""
CRITICALITY-BASED SURVIVAL ANALYSIS
====================================

HYPOTHESIS:
Survival is determined by distance from critical point in angiogenic network,
not by gene expression levels alone.

Criticality metrics:
1. Power-law exponent α (optimal ≈ 1.75)
2. Fractal dimension D (optimal ≈ 1.70)
3. Branching ratio σ (optimal ≈ 1.00)
4. Correlation length ξ (optimal → large)

RESULTS:
========

CRITICALITY METRIC DISTRIBUTIONS:
----------------------------------
Alpha:           {self.criticality_data['alpha'].mean():.3f} ± {self.criticality_data['alpha'].std():.3f}
Fractal dim:     {self.criticality_data['fractal_dim'].mean():.3f} ± {self.criticality_data['fractal_dim'].std():.3f}
Branching ratio: {self.criticality_data['branching_ratio'].mean():.3f} ± {self.criticality_data['branching_ratio'].std():.3f}
Corr length:     {self.criticality_data['corr_length'].mean():.3f} ± {self.criticality_data['corr_length'].std():.3f}

MODEL PERFORMANCE:
------------------
Model 1 (Criticality dist):   R² = {self.models['criticality_dist']['r2']*100:.4f}%
Model 2 (4 metrics):           R² = {self.models['four_metrics']['r2']*100:.4f}%
Model 3 (Crit + genes):        R² = {self.models['crit_plus_genes']['r2']*100:.4f}%
Model 4 (Full):                R² = {self.models['full']['r2']*100:.4f}%

COMPARISON TO PREVIOUS MODELS:
-------------------------------
State Space (THBS+Int+Var):    R² = 0.0435%
Cascade (ProAngio+THBS+...):   R² = 0.4943%
Criticality (Full):            R² = {self.models['full']['r2']*100:.4f}%

"""
        
        best_r2 = self.models['full']['r2']
        
        if best_r2 > 0.10:  # 10%
            improvement = (best_r2 / 0.004943)
            report += f"""
✓✓✓ BREAKTHROUGH: {improvement:.1f}× BETTER THAN CASCADE MODEL

Criticality-based approach explains {best_r2*100:.2f}% of survival variance.
This is {improvement:.0f}× better than previous models (<0.5%).

KEY FINDING: Distance from critical point is primary determinant of survival.
Patients NEAR (but not AT) criticality have optimal survival.

INTERPRETATION:
- AT criticality: Chaotic, unstable angiogenesis → Poor survival
- NEAR criticality: Adaptive, flexible network → Best survival  
- FAR from criticality: Rigid, unable to respond → Poor survival

This U-shaped relationship is signature of self-organized criticality (SOC).
"""
        elif best_r2 > 0.02:  # 2%
            improvement = (best_r2 / 0.004943)
            report += f"""
✓ MODERATE SUCCESS: {improvement:.1f}× better than cascade model

Criticality metrics improve prediction {improvement:.1f}-fold, but absolute R² 
remains modest ({best_r2*100:.2f}%). This suggests:

1. Angiogenic state is ONE of many factors (immune, metabolic, etc.)
2. Criticality captures SOME but not ALL relevant structure
3. May need additional dimensions beyond α, D, σ, ξ
"""
        else:
            report += f"""
✗ CRITICALITY DOES NOT SUBSTANTIALLY IMPROVE PREDICTION

R² = {best_r2*100:.4f}% is only marginally better than cascade ({0.4943:.4f}%).

Possible explanations:
1. Angiogenesis is weak survival determinant (true signal is elsewhere)
2. Criticality metrics are noisy estimates with 100-neighbor windows
3. Need different criticality signatures (avalanche dynamics, etc.)
4. Cancer does not operate near criticality
"""
        
        report += """

FULL MODEL COEFFICIENTS:
------------------------
"""
        
        full_model = self.models['full']['model']
        coef_names = ['Alpha', 'Fractal_dim', 'Branching', 'Corr_length', 'THBS', 'ProAngio']
        for name, coef in zip(coef_names, full_model.coef_):
            report += f"  {name:<15}: {coef:>8.4f}\n"
        
        report += "\n" + "="*70 + "\n"
        
        print(report)
        
        with open('../results/criticality_survival_report.txt', 'w') as f:
            f.write(report)
        
        print("\nReport saved to: ../results/criticality_survival_report.txt")
    
    def run_full_analysis(self):
        """Run complete criticality analysis"""
        result = self.calculate_patient_criticality_metrics()
        if result is None or len(result) == 0:
            print("\nANALYSIS FAILED: Could not calculate criticality metrics")
            return
        
        result = self.calculate_distance_from_criticality()
        if result is None or len(result) == 0:
            print("\nANALYSIS FAILED: Could not calculate distances from criticality")
            return
        
        self.test_survival_prediction()
        self.test_u_shaped_relationship()
        self.visualize_criticality()
        self.generate_final_report()
        
        print("\n" + "="*70)
        print("CRITICALITY ANALYSIS COMPLETE")
        print("="*70)
        
        # Save criticality data for vulnerability analysis
        print("\nSaving criticality data...")
        with open('../results/criticality_data.pkl', 'wb') as f:
            pickle.dump(self.criticality_data, f)
        print("Saved: ../results/criticality_data.pkl")


if __name__ == "__main__":
    import os
    
    expression_path = '../data/TCGA_expression.tsv'
    clinical_path = '../data/TCGA_clinical.tsv'
    
    if not os.path.exists(expression_path):
        print("Expression data not found!")
        exit(1)
    
    analyzer = CriticalityAnalysis(expression_path, clinical_path)
    analyzer.run_full_analysis()
