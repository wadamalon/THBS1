#!/usr/bin/env python3
"""
Download TCGA clinical survival data
"""

import requests
import pandas as pd
import gzip
import shutil

def download_clinical_data():
    """Download TCGA Pan-Cancer clinical data from UCSC Xena"""
    
    print("Downloading TCGA clinical data...")
    
    # TCGA Pan-Cancer survival data
    url = "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/Survival_SupplementalTable_S1_20171025_xena_sp"
    
    output_path = '../data/TCGA_clinical.tsv'
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"✓ Downloaded clinical data to {output_path}")
        
        # Check what we got
        df = pd.read_csv(output_path, sep='\t', nrows=5)
        print(f"\nColumns: {list(df.columns)}")
        print(f"Preview:\n{df.head()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to download: {e}")
        print("\nTrying alternative source...")
        
        # Alternative: GDC survival data
        alt_url = "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"
        
        try:
            response = requests.get(alt_url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Save compressed
            gz_path = '../data/TCGA_clinical.tsv.gz'
            with open(gz_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Decompress
            with gzip.open(gz_path, 'rb') as f_in:
                with open(output_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            print(f"✓ Downloaded and extracted clinical data to {output_path}")
            
            df = pd.read_csv(output_path, sep='\t', nrows=5)
            print(f"\nColumns: {list(df.columns)}")
            print(f"Preview:\n{df.head()}")
            
            return True
            
        except Exception as e2:
            print(f"✗ Alternative source also failed: {e2}")
            print("\n" + "="*60)
            print("MANUAL DOWNLOAD REQUIRED")
            print("="*60)
            print("\nPlease download clinical data manually from:")
            print("https://xenabrowser.net/datapages/?cohort=TCGA%20Pan-Cancer%20(PANCAN)")
            print("\nLook for: 'Survival data' or 'Phenotype and clinical data'")
            print(f"Save to: {output_path}")
            
            return False

if __name__ == "__main__":
    download_clinical_data()

