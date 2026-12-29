import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, EsmModel
from tdc.multi_pred import DTI

print("1. Loading BindingDB Dataset (Subset)...")
data = DTI(name='BindingDB_Kd')
data.harmonize_affinities(mode='mean')
df = data.get_data().head(2000) # Subset for fast execution

# Get only unique proteins (targets) to avoid redundant calculations
unique_proteins = df['Target'].unique()
print(f"Found {len(unique_proteins)} unique proteins.")

print("2. Downloading ESM-2 Model (This happens once)...")
# We use the 8-million parameter model for speed. 
# For your actual paper, you might use the 35M or 150M version.
model_name = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = EsmModel.from_pretrained(model_name)

# Use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()

protein_embeddings = {}

print(f"3. Extracting ESM-2 Embeddings on {device}...")
with torch.no_grad():
    for i, seq in enumerate(unique_proteins):
        # Truncate sequences longer than 1022 to fit the model's max length
        truncated_seq = seq[:1022] 
        
        inputs = tokenizer(truncated_seq, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = model(**inputs)
        
        # The output shape is (batch, sequence_length, hidden_dim).
        # We take the mean across the sequence length to get a single 1D vector per protein.
        hidden_states = outputs.last_hidden_state
        sequence_embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy()
        
        protein_embeddings[seq] = sequence_embedding
        
        if (i + 1) % 50 == 0:
            print(f"   Processed {i + 1}/{len(unique_proteins)} proteins...")

print("\n4. Mapping embeddings back to the dataframe...")
# Map the embeddings to a new column
df['Target_ESM2'] = df['Target'].map(protein_embeddings)

print("Saving processed features to disk...")
# Save as a pickle file because pandas handles numpy arrays better in .pkl than .csv
df.to_pickle("bindingdb_with_esm2.pkl")
print(f"Success! Saved {len(df)} rows. ESM-2 Vector size: {df['Target_ESM2'].iloc[0].shape}")

