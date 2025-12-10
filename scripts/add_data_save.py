#!/usr/bin/env python3
"""
Add data saving to critical_survival.py
"""

import shutil

SCRIPT_FILE = "critical_survival.py"
BACKUP_FILE = "critical_survival.py.backup_save"

print(f"Creating backup: {BACKUP_FILE}")
shutil.copy(SCRIPT_FILE, BACKUP_FILE)

print(f"Reading {SCRIPT_FILE}...")
with open(SCRIPT_FILE, 'r') as f:
    content = f.read()

print("Adding data save functionality...")

# Add pickle import at top
if "import pickle" not in content:
    content = content.replace(
        "import warnings",
        "import warnings\nimport pickle"
    )

# Add save at end of run_full_analysis
old_end = """        print("\\n" + "="*70)
        print("CRITICALITY ANALYSIS COMPLETE")
        print("="*70)"""

new_end = """        print("\\n" + "="*70)
        print("CRITICALITY ANALYSIS COMPLETE")
        print("="*70)
        
        # Save criticality data for vulnerability analysis
        print("\\nSaving criticality data...")
        with open('../results/criticality_data.pkl', 'wb') as f:
            pickle.dump(self.criticality_data, f)
        print("Saved: ../results/criticality_data.pkl")"""

content = content.replace(old_end, new_end)

print(f"Writing updated version to {SCRIPT_FILE}...")
with open(SCRIPT_FILE, 'w') as f:
    f.write(content)

print("✓ Data save functionality added!")
print("")
print("Now run:")
print("  1. python3 critical_survival.py        # Generate and save data")
print("  2. python3 cancer_vulnerability_analysis.py  # Analyze THBS1's role")

