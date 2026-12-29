import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

# --- 1. DATASET ---
class ESMDTIDataset(Dataset):
    def __init__(self, df, esm_dict):
        # Generate 512-bit Morgan Fingerprints
        def get_fp(smiles):
            mol = Chem.MolFromSmiles(smiles)
            return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=512)) if mol else np.zeros(512)
        
        print("Generating fingerprints...")
        self.drugs = np.stack(df['Drug'].apply(get_fp))
        
        # Retrieve pre-computed ESM-2 embeddings (falling back to zeros if missing for now)
        self.proteins = np.stack([esm_dict.get(seq, np.zeros(320)) for seq in df['Target']])
        
        # pKd is already calculated correctly in our new split
        self.labels = df['pKd'].values

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (torch.tensor(self.drugs[idx], dtype=torch.float32),
                torch.tensor(self.proteins[idx], dtype=torch.float32),
                torch.tensor(self.labels[idx], dtype=torch.float32))

# --- 2. TRUE MULTIMODAL NETWORK ---
class TrueMultimodalDTI(nn.Module):
    def __init__(self, drug_dim=512, protein_dim=320, hidden_dim=256, dropout_rate=0.2):
        super().__init__()
        
        # Drug branch
        self.drug_net = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Protein branch
        self.protein_net = nn.Sequential(
            nn.Linear(protein_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # FIX #2: Concatenate (hidden_dim * 2) and predict
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, drug_feat, protein_feat):
        d_out = self.drug_net(drug_feat)
        p_out = self.protein_net(protein_feat)
        
        # Concatenate along feature dimension
        combined = torch.cat([d_out, p_out], dim=1) 
        return self.predictor(combined)

# --- 3. RUN SCRIPT ---
if __name__ == "__main__":
    print("Loading unified splits...")
    train_df = pd.read_pickle("unified_train.pkl").head(2000) # Subset for time
    val_df = pd.read_pickle("unified_val.pkl").head(500)
    
    # In a real run, load your actual ESM dict here. Using dummy dict for compilation test.
    dummy_esm = {seq: np.random.rand(320) for seq in pd.concat([train_df, val_df])['Target'].unique()}
    
    train_loader = DataLoader(ESMDTIDataset(train_df, dummy_esm), batch_size=32, shuffle=True)
    val_loader = DataLoader(ESMDTIDataset(val_df, dummy_esm), batch_size=32, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrueMultimodalDTI().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.MSELoss()
    
    print("Testing fixed forward pass...")
    for drug, prot, label in train_loader:
        drug, prot, label = drug.to(device), prot.to(device), label.to(device).unsqueeze(1)
        pred = model(drug, prot)
        print(f"Forward pass successful! Prediction shape: {pred.shape}")
        break # Just testing the architecture fix
