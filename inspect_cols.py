import pandas as pd
import os

# Use absolute path to ensure file is found
current_dir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(current_dir, r'data\raw\PMdata\osfstorage-archive\pmdata\p01\pmsys\wellness.csv')

print(f"Attempting to read: {path}")
print(f"File exists: {os.path.exists(path)}\n")

if os.path.exists(path):
    df = pd.read_csv(path)
    print("--- Actual Column Names ---")
    print(df.columns.tolist())
    print("\n--- First 2 rows ---")
    print(df.head(2))
else:
    print(f"ERROR: File not found at {path}")