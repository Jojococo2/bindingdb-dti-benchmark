import numpy as np
from tdc.multi_pred import DTI
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("1. Loading and splitting BindingDB data...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')
splits = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2])

# Take a subset for a fast test run
train_subset = splits['train'].head(5000).copy()
test_subset = splits['test'].head(1000).copy()

# Feature 1: Drug Representation (Morgan Fingerprint)
def get_morgan_fingerprint(smiles, radius=2, n_bits=512):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
    except:
        pass
    return np.zeros(n_bits)

# Feature 2: Target Representation (Amino Acid Composition)
def get_aac(sequence):
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(sequence).upper()
    if len(seq) == 0:
        return np.zeros(20)
    return np.array([seq.count(aa) / len(seq) for aa in amino_acids])

print("2. Extracting Features (This takes a minute)...")
train_drug_fps = np.stack(train_subset['Drug'].apply(get_morgan_fingerprint).values)
train_target_aacs = np.stack(train_subset['Target'].apply(get_aac).values)
X_train = np.concatenate([train_drug_fps, train_target_aacs], axis=1)

# Transform raw Kd to log scale (pKd) for better model convergence
y_train = np.log10(train_subset['Y'].values + 1e-10) 

test_drug_fps = np.stack(test_subset['Drug'].apply(get_morgan_fingerprint).values)
test_target_aacs = np.stack(test_subset['Target'].apply(get_aac).values)
X_test = np.concatenate([test_drug_fps, test_target_aacs], axis=1)
y_test = np.log10(test_subset['Y'].values + 1e-10)

print(f"   Done! Training matrix shape: {X_train.shape}")

print("3. Training Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

print("4. Evaluating on completely unseen Test Drugs...")
predictions = rf_model.predict(X_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"\n--- RESULTS ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R2) Score:     {r2:.4f}")

