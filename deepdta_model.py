import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepDTA(nn.Module):
    def __init__(self, num_smiles_chars=65, num_amino_acids=26, 
                 embed_dim=128, num_filters=32, 
                 fc1_dim=1024, fc2_dim=1024, fc3_dim=512):
        super(DeepDTA, self).__init__()
        
        # --- 1. Drug (SMILES) Branch ---
        # Converts integer character tokens into dense vectors
        self.drug_embedding = nn.Embedding(num_smiles_chars, embed_dim)
        self.drug_cnn1 = nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=4)
        self.drug_cnn2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters * 2, kernel_size=6)
        self.drug_cnn3 = nn.Conv1d(in_channels=num_filters * 2, out_channels=num_filters * 3, kernel_size=8)
        
        # --- 2. Target (Protein) Branch ---
        self.target_embedding = nn.Embedding(num_amino_acids, embed_dim)
        self.target_cnn1 = nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=4)
        self.target_cnn2 = nn.Conv1d(in_channels=num_filters, out_channels=num_filters * 2, kernel_size=8)
        self.target_cnn3 = nn.Conv1d(in_channels=num_filters * 2, out_channels=num_filters * 3, kernel_size=12)
        
        # --- 3. Fully Connected Layers (The Predictor) ---
        # 96 filters from drug + 96 filters from protein = 192 input size
        self.fc1 = nn.Linear(num_filters * 6, fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        self.fc3 = nn.Linear(fc2_dim, fc3_dim)
        self.out = nn.Linear(fc3_dim, 1) # Final output is a single affinity value
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, drug_seq, target_seq):
        # Process Drug
        x_drug = self.drug_embedding(drug_seq)
        # PyTorch Conv1d expects shape (batch, channels, length)
        x_drug = x_drug.permute(0, 2, 1) 
        x_drug = F.relu(self.drug_cnn1(x_drug))
        x_drug = F.relu(self.drug_cnn2(x_drug))
        x_drug = F.relu(self.drug_cnn3(x_drug))
        x_drug, _ = torch.max(x_drug, dim=2) # Global Max Pooling
        
        # Process Target
        x_target = self.target_embedding(target_seq)
        x_target = x_target.permute(0, 2, 1)
        x_target = F.relu(self.target_cnn1(x_target))
        x_target = F.relu(self.target_cnn2(x_target))
        x_target = F.relu(self.target_cnn3(x_target))
        x_target, _ = torch.max(x_target, dim=2) # Global Max Pooling
        
        # Concatenate and Predict
        x_combined = torch.cat((x_drug, x_target), dim=1)
        x = self.dropout(F.relu(self.fc1(x_combined)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.dropout(F.relu(self.fc3(x)))
        prediction = self.out(x)
        
        return prediction

