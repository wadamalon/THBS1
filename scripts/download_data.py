#!/usr/bin/env python3
"""
Download THBS1 expression data from UCSC Xena Browser
This is the easiest public source for TCGA data
"""

import urllib.request
import gzip
import shutil

def download_tcga_data():
    print("Downloading TCGA Pan-Cancer gene expression data...")
    print("This file is ~500MB, will take a few minutes...")
    
    # UCSC Xena has preprocessed TCGA data
    url = "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"
    
    output_file = "../data/TCGA_expression.gz"
    
    try:
        urllib.request.urlretrieve(url, output_file)
        print(f"Downloaded to {output_file}")
        
        # Extract
        print("Extracting...")
        with gzip.open(output_file, 'rb') as f_in:
            with open('../data/TCGA_expression.tsv', 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        
        print("Extraction complete!")
        print("Data saved to: ../data/TCGA_expression.tsv")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nCreating example data instead for testing...")
        create_example_data()
        return False

def create_example_data():
    """Create synthetic data for testing if download fails"""
    import pandas as pd
    import numpy as np
    
    np.random.seed(42)
    n_samples = 5000
    
    # Simulate THBS1 expression with bimodal distribution (suggests phase transition)
    low_expr = np.random.lognormal(1, 0.5, n_samples//3)
    high_expr = np.random.lognormal(3, 0.5, n_samples//3)  
    mid_expr = np.random.lognormal(2, 0.8, n_samples//3)
    
    thbs1 = np.concatenate([low_expr, mid_expr, high_expr])
    np.random.shuffle(thbs1)
    
    data = pd.DataFrame({
        'sample_id': [f'TCGA-{i:04d}' for i in range(n_samples)],
        'cancer_type': np.random.choice(['BRCA', 'LUAD', 'GBM', 'COAD', 'OV'], n_samples),
        'THBS1_expression': thbs1,
        'survival_months': np.random.exponential(24, n_samples),
        'vital_status': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
        'age': np.random.normal(60, 12, n_samples),
        'stage': np.random.choice(['I', 'II', 'III', 'IV'], n_samples)
    })
    
    data.to_csv('../data/THBS1_example_data.csv', index=False)
    print("Created example dataset: ../data/THBS1_example_data.csv")
    print("This is synthetic data for testing the analysis pipeline")

if __name__ == "__main__":
    print("="*60)
    print("THBS1 TCGA Data Downloader")
    print("="*60 + "\n")
    
    success = download_tcga_data()
    
    if success:
        print("\n✓ Real TCGA data downloaded successfully")
    else:
        print("\n✓ Example data created for testing")
    
    print("\nNext step: Run the analysis script")
    print("="*60)
