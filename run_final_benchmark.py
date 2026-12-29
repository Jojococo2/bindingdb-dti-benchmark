import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
from transformers import AutoTokenizer, EsmModel

print("1. Loading Unified Splits...")
# Increase these limits for the final overnight paper run
train_df = pd.read_pickle("unified_train.pkl").head(2000) 
test_df = pd.read_pickle("unified_test.pkl").head(500)

y_train = train_df['pKd'].values
y_test = test_df['pKd'].values

# --- METRICS ---
def concordance_index(y_true, y_pred):
    matrix_pred = np.subtract.outer(y_pred, y_pred)
    matrix_true = np.subtract.outer(y_true, y_true)
    mask = (matrix_true > 0) & np.triu(np.ones_like(matrix_true), k=1).astype(bool)
    if not np.any(mask): return 0.0
    return (np.sum(matrix_pred[mask] > 0) + 0.5 * np.sum(matrix_pred[mask] == 0)) / np.sum(mask)

def print_metrics(name, y_t, y_p):
    mse = mean_squared_error(y_t, y_p)
    ci = concordance_index(y_t, y_p)
    r, _ = pearsonr(y_t, y_p)
    print(f"{name} -> MSE: {mse:.4f} | CI: {ci:.4f} | Pearson R: {r:.4f}")
    return mse, ci, r

# --- FEATURE EXTRACTION (Baseline) ---
print("2. Computing Baseline Features...")
def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)

def get_aac(seq):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = str(seq).upper()
    return np.array([seq.count(a)/len(seq) for a in aa]) if len(seq)>0 else np.zeros(20)

X_train_fp = np.stack(train_df['Drug'].apply(get_fp))
X_test_fp = np.stack(test_df['Drug'].apply(get_fp))
X_train_rf = np.concatenate([X_train_fp, np.stack(train_df['Target'].apply(get_aac))], axis=1)
X_test_rf = np.concatenate([X_test_fp, np.stack(test_df['Target'].apply(get_aac))], axis=1)

print("\n[Running] Model 1: Random Forest Baseline...")
rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X_train_rf, y_train)
rf_preds = rf.predict(X_test_rf)
rf_mse, rf_ci, rf_r = print_metrics("Random Forest", y_test, rf_preds)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nPyTorch using device: {device}")

# --- TRUE DEEPDTA (1D CNNs) ---
print("\n3. Preparing True DeepDTA...")
SMILES_CHARS = ['#', '%', ')', '(', '+', '-', '.', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'Y', 'Z', '[', '\\', ']', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'y']
SMILES_DICT = {char: idx + 1 for idx, char in enumerate(SMILES_CHARS)}
AMINO_ACIDS = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]
PROTEIN_DICT = {char: idx + 1 for idx, char in enumerate(AMINO_ACIDS)}

def label_encode(seq, d, max_len):
    enc = np.zeros(max_len, dtype=int)
    for i, c in enumerate(str(seq)[:max_len]): enc[i] = d.get(c, 0)
    return enc

class DTIDataset(Dataset):
    def __init__(self, df):
        self.smiles = [label_encode(s, SMILES_DICT, 100) for s in df['Drug']]
        self.proteins = [label_encode(p, PROTEIN_DICT, 1000) for p in df['Target']]
        self.labels = df['pKd'].values
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return torch.tensor(self.smiles[idx], dtype=torch.long), torch.tensor(self.proteins[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float32)

class TrueDeepDTA(nn.Module):
    def __init__(self):
        super().__init__()
        self.smi_emb = nn.Embedding(len(SMILES_DICT) + 1, 128)
        self.prot_emb = nn.Embedding(len(PROTEIN_DICT) + 1, 128)
        
        self.smi_cnn = nn.Sequential(nn.Conv1d(128, 32, 4), nn.ReLU(), nn.Conv1d(32, 64, 6), nn.ReLU(), nn.Conv1d(64, 96, 8), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.prot_cnn = nn.Sequential(nn.Conv1d(128, 32, 4), nn.ReLU(), nn.Conv1d(32, 64, 8), nn.ReLU(), nn.Conv1d(64, 96, 12), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        
        self.fc = nn.Sequential(nn.Linear(192, 1024), nn.ReLU(), nn.Dropout(0.1), nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.1), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 1))

    def forward(self, smi, prot):
        smi_f = self.smi_cnn(self.smi_emb(smi).permute(0, 2, 1)).squeeze(-1)
        prot_f = self.prot_cnn(self.prot_emb(prot).permute(0, 2, 1)).squeeze(-1)
        return self.fc(torch.cat([smi_f, prot_f], dim=1))

# --- TRUE ESM-2 MULTIMODAL ---
print("\n4. Extracting True ESM-2 Embeddings (8M Model)...")
tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
esm_model = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D").to(device).eval()

def get_esm_embeddings(df):
    unique_prots = df['Target'].unique()
    emb_dict = {}
    with torch.no_grad():
        for p in unique_prots:
            inputs = tokenizer(p[:1022], return_tensors="pt", padding=True, truncation=True).to(device)
            emb_dict[p] = esm_model(**inputs).last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
    return np.stack(df['Target'].map(emb_dict))

X_train_esm = get_esm_embeddings(train_df)
X_test_esm = get_esm_embeddings(test_df)

class ESMDataset(Dataset):
    def __init__(self, fp, esm, y):
        self.fp, self.esm, self.y = torch.tensor(fp, dtype=torch.float32), torch.tensor(esm, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.fp[idx], self.esm[idx], self.y[idx]

class TrueESMFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.drug_net = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2))
        self.prot_net = nn.Sequential(nn.Linear(320, 256), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, fp, esm):
        return self.head(torch.cat([self.drug_net(fp), self.prot_net(esm)], dim=1))

# --- TRAINING ROUTINE ---
def train_dl(model, train_loader, test_loader, epochs=10, lr=0.001):
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for e in range(epochs):
        model.train()
        for x1, x2, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(x1.to(device), x2.to(device)).squeeze(), y.to(device))
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for x1, x2, _ in test_loader: preds.extend(model(x1.to(device), x2.to(device)).cpu().numpy().flatten())
    return np.array(preds)

print("\n[Running] Model 2: True DeepDTA...")
dta_preds = train_dl(TrueDeepDTA(), DataLoader(DTIDataset(train_df), batch_size=64, shuffle=True), DataLoader(DTIDataset(test_df), batch_size=64, shuffle=False), lr=0.001)
dta_mse, dta_ci, dta_r = print_metrics("DeepDTA", y_test, dta_preds)

print("\n[Running] Model 3: True ESM-2 Fusion...")
esm_preds = train_dl(TrueESMFusion(), DataLoader(ESMDataset(X_train_fp, X_train_esm, y_train), batch_size=32, shuffle=True), DataLoader(ESMDataset(X_test_fp, X_test_esm, y_test), batch_size=32, shuffle=False), lr=0.0005)
esm_mse, esm_ci, esm_r = print_metrics("ESM-2 Fusion", y_test, esm_preds)

# --- PLOT FIGURE 4 ---
print("\nGenerating Figure 4...")
models = ['Random Forest\n(Baseline)', 'DeepDTA\n(True CNNs)', 'ESM-2 Fusion\n(Proposed)']
mse_scores = [rf_mse, dta_mse, esm_mse]
ci_scores = [rf_ci, dta_ci, esm_ci]

x = np.arange(len(models))
width = 0.35
fig, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
ax1.bar(x - width/2, mse_scores, width, label='MSE (Lower is Better)', color='crimson')
ax1.set_ylabel('Mean Squared Error (MSE)', color='crimson', fontsize=12)
ax1.tick_params(axis='y', labelcolor='crimson')

ax2 = ax1.twinx()
ax2.bar(x + width/2, ci_scores, width, label='Concordance Index (Higher is Better)', color='royalblue')
ax2.set_ylabel('Concordance Index (CI)', color='royalblue', fontsize=12)
ax2.tick_params(axis='y', labelcolor='royalblue')
ax2.set_ylim(min(0.5, max(0.0, min(ci_scores)-0.05)), min(1.0, max(ci_scores)+0.05))

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=11)
plt.title('Figure 4: Model Comparison on Unseen Test Compounds', fontsize=14)
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
plt.tight_layout()
plt.savefig('Figure_4_Benchmark_final.png', bbox_inches='tight')
print("Success! Authentic metrics generated.")
