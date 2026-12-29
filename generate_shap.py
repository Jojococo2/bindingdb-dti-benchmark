import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from tdc.multi_pred import DTI
from rdkit import Chem
from rdkit.Chem import AllChem

print("Loading data & training a quick Random Forest...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')
df = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2])['train'].head(1000)

def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)

def get_aac(seq):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(seq).upper()
    return np.array([seq.count(a)/len(seq) for a in aa]) if len(seq)>0 else np.zeros(20)

X = np.concatenate([np.stack(df['Drug'].apply(get_fp)), np.stack(df['Target'].apply(get_aac))], axis=1)
y = np.log10(df['Y'].values + 1e-10)

rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X, y)

print("Calculating SHAP values (This might take a minute)...")
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X[:200]) 

print("Plotting SHAP Summary...")
plt.figure(figsize=(10, 6), dpi=300)

fp_names = [f"FP_Bit_{i}" for i in range(512)]
aa_names = [f"AAC_{a}" for a in "ACDEFGHIKLMNPQRSTVWY"]
feature_names = fp_names + aa_names

shap.summary_plot(shap_values, X[:200], feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('Figure_2_SHAP.png')
print("Saved Figure_2_SHAP.png!")
