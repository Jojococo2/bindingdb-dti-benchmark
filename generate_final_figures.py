import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestRegressor
from rdkit import Chem
from rdkit.Chem import AllChem

print("1. Loading Unified Data...")
train_df = pd.read_pickle("unified_train.pkl")
test_df = pd.read_pickle("unified_test.pkl")

# --- FIX #5 & #6a: EDA FIGURE WITH CORRECT MATH & CENSORING ---
print("2. Generating Figure 2 (EDA)...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

# Note: Kd = 10,000 nM translates to pKd = 9 - log10(10000) = 5.0
sns.histplot(train_df['pKd'], bins=50, kde=True, ax=axes[0], color='coral')
axes[0].axvline(x=5.0, color='red', linestyle='--', label='Assay Limit (10µM)')
axes[0].set_title("A. Distribution of Binding Affinities")
axes[0].set_xlabel("True $pK_d$ ($9 - \log_{10}(K_d$ in nM))")
axes[0].set_ylabel("Frequency")
axes[0].legend()

train_df['Target_Length'] = train_df['Target'].apply(len)
sns.histplot(train_df['Target_Length'], bins=50, kde=True, ax=axes[1], color='teal')
axes[1].set_title("B. Target Protein Sequence Lengths")
axes[1].set_xlabel("Number of Amino Acids")
axes[1].set_xlim(0, 2000)

plt.tight_layout()
plt.savefig('Figure_2_EDA.png')
print("Saved Figure_2_EDA.png!")

# --- FIX #6b: SHAP ON TEST SET ---
print("\n3. Training Baseline for SHAP...")
def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)

def get_aac(seq):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(seq).upper()
    return np.array([seq.count(a)/len(seq) for a in aa]) if len(seq)>0 else np.zeros(20)

# Train on a subset of TRAIN for speed
train_sub = train_df.head(1000)
X_train = np.concatenate([np.stack(train_sub['Drug'].apply(get_fp)), np.stack(train_sub['Target'].apply(get_aac))], axis=1)
y_train = train_sub['pKd'].values

rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X_train, y_train)

print("4. Calculating SHAP values on TEST data...")
# Evaluate on a subset of TEST (unseen data)
test_sub = test_df.head(200)
X_test = np.concatenate([np.stack(test_sub['Drug'].apply(get_fp)), np.stack(test_sub['Target'].apply(get_aac))], axis=1)

explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

print("Plotting SHAP Summary...")
plt.figure(figsize=(10, 6), dpi=300)
feature_names = [f"FP_Bit_{i}" for i in range(512)] + [f"AAC_{a}" for a in "ACDEFGHIKLMNPQRSTVWY"]

shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
plt.title("SHAP Feature Importance (Evaluated on Unseen Test Set)")
plt.tight_layout()
plt.savefig('Figure_5_SHAP.png')
print("Saved Figure_5_SHAP.png!")
