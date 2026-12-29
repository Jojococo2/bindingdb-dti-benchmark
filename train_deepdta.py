import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tdc.multi_pred import DTI

# Import the architecture we just built
from deepdta_model import DeepDTA

# --- 1. TOKENIZATION DICTIONARIES ---
# Standard character vocabularies used in the DeepDTA paper
SMILES_CHARS = ['#', '%', ')', '(', '+', '-', '.', '0', '1', '2', '3', '4', 
                '5', '6', '7', '8', '9', '=', 'A', 'B', 'C', 'D', 'E', 'F', 
                'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 
                'U', 'V', 'W', 'Y', 'Z', '[', '\\', ']', 'a', 'b', 'c', 'd', 
                'e', 'f', 'g', 'h', 'i', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 
                's', 't', 'u', 'y']
SMILES_DICT = {char: idx + 1 for idx, char in enumerate(SMILES_CHARS)}

AMINO_ACIDS = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", 
               "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]
PROTEIN_DICT = {char: idx + 1 for idx, char in enumerate(AMINO_ACIDS)}

# --- 2. ENCODING FUNCTION ---
def label_encode(sequence, dictionary, max_length):
    """Converts string characters to integers, truncates, and pads with 0s."""
    encoded = np.zeros(max_length, dtype=int)
    for i, char in enumerate(str(sequence)[:max_length]):
        encoded[i] = dictionary.get(char, 0) # Unknown characters get 0
    return encoded

# --- 3. PYTORCH DATASET CLASS ---
class DTIDataset(Dataset):
    def __init__(self, df, max_smiles_len=100, max_prot_len=1000):
        self.smiles = [label_encode(s, SMILES_DICT, max_smiles_len) for s in df['Drug']]
        self.proteins = [label_encode(p, PROTEIN_DICT, max_prot_len) for p in df['Target']]
        # Log transform the Kd values (pKd)
        self.labels = np.log10(df['Y'].values + 1e-10)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (torch.tensor(self.smiles[idx], dtype=torch.long),
                torch.tensor(self.proteins[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.float32))

# --- 4. LOAD AND PREPARE DATA ---
print("Loading BindingDB Dataset (Subset for testing)...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')
splits = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2])

train_df, valid_df = splits['train'].head(2000), splits['valid'].head(500)

train_dataset = DTIDataset(train_df)
valid_dataset = DTIDataset(valid_df)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False)

# --- 5. INITIALIZE MODEL & TRAINING COMPONENTS ---
# Dictionaries + 1 to account for the '0' padding token
model = DeepDTA(num_smiles_chars=len(SMILES_DICT) + 1, 
                num_amino_acids=len(PROTEIN_DICT) + 1)

# Use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 6. TRAINING LOOP ---
epochs = 5
print(f"\nStarting training on {device}...")

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    
    for batch_smiles, batch_proteins, batch_labels in train_loader:
        batch_smiles = batch_smiles.to(device)
        batch_proteins = batch_proteins.to(device)
        batch_labels = batch_labels.to(device).unsqueeze(1) # Match output shape
        
        optimizer.zero_grad()
        predictions = model(batch_smiles, batch_proteins)
        
        loss = criterion(predictions, batch_labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        
    avg_train_loss = train_loss / len(train_loader)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_smiles, batch_proteins, batch_labels in valid_loader:
            batch_smiles, batch_proteins, batch_labels = batch_smiles.to(device), batch_proteins.to(device), batch_labels.to(device).unsqueeze(1)
            preds = model(batch_smiles, batch_proteins)
            val_loss += criterion(preds, batch_labels).item()
            
    avg_val_loss = val_loss / len(valid_loader)
    print(f"Epoch {epoch+1}/{epochs} | Train Loss (MSE): {avg_train_loss:.4f} | Val Loss (MSE): {avg_val_loss:.4f}")
