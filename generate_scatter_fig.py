import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from rdkit import Chem
from rdkit.Chem import AllChem

print("1. Loading Unified Splits...")
# Using the same subset sizes as our final benchmark
train_df = pd.read_pickle("unified_train.pkl").head(2000)
test_df = pd.read_pickle("unified_test.pkl").head(500)

y_train = train_df['pKd'].values
y_test = test_df['pKd'].values

# Custom CI function
def concordance_index(y_true, y_pred):
    matrix_pred = np.subtract.outer(y_pred, y_pred)
    matrix_true = np.subtract.outer(y_true, y_true)
    mask = (matrix_true > 0) & np.triu(np.ones_like(matrix_true), k=1).astype(bool)
    if not np.any(mask): return 0.0
    return (np.sum(matrix_pred[mask] > 0) + 0.5 * np.sum(matrix_pred[mask] == 0)) / np.sum(mask)

print("2. Extracting Features...")
def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)

def get_aac(seq):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(seq).upper()
    return np.array([seq.count(a)/len(seq) for a in aa]) if len(seq)>0 else np.zeros(20)

X_train_rf = np.concatenate([np.stack(train_df['Drug'].apply(get_fp)), np.stack(train_df['Target'].apply(get_aac))], axis=1)
X_test_rf = np.concatenate([np.stack(test_df['Drug'].apply(get_fp)), np.stack(test_df['Target'].apply(get_aac))], axis=1)

print("3. Training Random Forest Baseline...")
rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X_train_rf, y_train)
y_pred = rf.predict(X_test_rf)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred)
ci = concordance_index(y_test, y_pred)
r, _ = pearsonr(y_test, y_pred)

print("4. Generating Figure 3 (Scatter Plot)...")
plt.figure(figsize=(7, 6), dpi=300)
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, color='royalblue', edgecolor='w', s=50)

# Plot the perfect prediction line (y=x)
min_val = min(min(y_test), min(y_pred))
max_val = max(max(y_test), max(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')

# Add the metrics box
metrics_text = f"MSE: {mse:.2f}\nCI: {ci:.2f}\nPearson R: {r:.2f}"
plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.title("Figure 3: Random Forest Predictions on Unseen Compounds", fontsize=13)
plt.xlabel("True Experimental $pK_d$", fontsize=12)
plt.ylabel("Predicted $pK_d$", fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('Figure_3_Baseline_Scatter.png', bbox_inches='tight')
print("Saved Figure_3_Baseline_Scatter.png successfully!")
