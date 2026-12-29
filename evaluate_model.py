import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tdc.multi_pred import DTI
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
from lifelines.utils import concordance_index

# --- 1. QUICK DATA & MODEL SETUP (From previous step) ---
print("Loading data and featurizing (Subset)...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')
splits = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2])
train_subset, test_subset = splits['train'].head(2000), splits['test'].head(500)

def get_morgan_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)

def get_aac(seq):
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(seq).upper()
    return np.array([seq.count(aa)/len(seq) for aa in amino_acids]) if len(seq) > 0 else np.zeros(20)

X_train = np.concatenate([np.stack(train_subset['Drug'].apply(get_morgan_fingerprint)), 
                          np.stack(train_subset['Target'].apply(get_aac))], axis=1)
y_train = np.log10(train_subset['Y'].values + 1e-10)

X_test = np.concatenate([np.stack(test_subset['Drug'].apply(get_morgan_fingerprint)), 
                         np.stack(test_subset['Target'].apply(get_aac))], axis=1)
y_test = np.log10(test_subset['Y'].values + 1e-10)

print("Training Random Forest...")
rf_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
predictions = rf_model.predict(X_test)

# --- 2. ADVANCED BIOINFORMATICS EVALUATION ---
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
# Concordance Index measures ranking order (did it correctly rank stronger binders over weaker ones?)
ci = concordance_index(y_test, predictions) 
# Pearson R measures linear correlation
pearson_r, p_value = pearsonr(y_test, predictions)

print(f"\n--- PUBLICATION METRICS ---")
print(f"MSE:               {mse:.4f}")
print(f"R2 Score:          {r2:.4f}")
print(f"Concordance Index: {ci:.4f}")
print(f"Pearson R:         {pearson_r:.4f}")

# --- 3. PLOT PUBLICATION-QUALITY FIGURE ---
print("\nGenerating Figure_1_Baseline.png...")
plt.figure(figsize=(8, 6), dpi=300) # 300 DPI is required by most journals
sns.scatterplot(x=y_test, y=predictions, alpha=0.5, edgecolor='w', s=60, color='dodgerblue')

# Plot the ideal 1:1 fit line
min_val = min(y_test.min(), predictions.min())
max_val = max(y_test.max(), predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

plt.title("Baseline Model: Predicted vs. Actual Binding Affinity ($pKd$)", fontsize=14)
plt.xlabel("Actual Affinity ($pKd$)", fontsize=12)
plt.ylabel("Predicted Affinity ($pKd$)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper left')

# Add metrics text box
metrics_text = f"MSE: {mse:.2f}\nCI: {ci:.2f}\n$R_p$: {pearson_r:.2f}"
plt.text(0.95, 0.05, metrics_text, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='bottom', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('Figure_1_Baseline.png')
print("Plot saved successfully to your folder.")

