import pandas as pd
import numpy as np
from tdc.multi_pred import DTI

print("1. Loading BindingDB Kd Dataset...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')

print("2. Generating Universal Cold-Drug Split...")
# Do the split FIRST before modifying the data structure
splits = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2], seed=42)

def process_split(df, name):
    original_len = len(df)
    # FIX #4 & #5: Remove impossible Y <= 0 values which break log calculations
    df = df[df['Y'] > 0].copy()
    
    # True pKd = -log10(Kd_in_Molar) = -log10(Kd_in_nM * 10^-9) = 9 - log10(Kd_in_nM)
    df['pKd'] = 9.0 - np.log10(df['Y'])
    print(f"{name} Split: {len(df)} rows (removed {original_len - len(df)} bad rows).")
    return df

print("\n3. Cleaning and Calculating True pKd...")
train_df = process_split(splits['train'], "Train")
val_df = process_split(splits['valid'], "Validation")
test_df = process_split(splits['test'], "Test")

# Save these so every model script loads the exact same data
train_df.to_pickle("unified_train.pkl")
val_df.to_pickle("unified_val.pkl")
test_df.to_pickle("unified_test.pkl")
print("\nSuccess! Saved unified_train.pkl, unified_val.pkl, and unified_test.pkl!")
