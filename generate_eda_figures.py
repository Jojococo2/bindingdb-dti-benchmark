import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tdc.multi_pred import DTI

print("Loading Data...")
data = DTI(name='BindingDB_Kd')
df = data.get_data()

# Calculate log affinity and sequence lengths
df['pKd'] = np.log10(df['Y'] + 1e-10)
df['Target_Length'] = df['Target'].apply(len)

print("Generating Figure 2 (EDA)...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

# Subplot A: Binding Affinity Distribution
sns.histplot(df['pKd'], bins=50, kde=True, ax=axes[0], color='coral')
axes[0].set_title("A. Distribution of Binding Affinities ($pK_d$)")
axes[0].set_xlabel("$pK_d$ Value")
axes[0].set_ylabel("Frequency")

# Subplot B: Protein Sequence Lengths
sns.histplot(df['Target_Length'], bins=50, kde=True, ax=axes[1], color='teal')
axes[1].set_title("B. Target Protein Sequence Lengths")
axes[1].set_xlabel("Number of Amino Acids")
axes[1].set_ylabel("Frequency")
axes[1].set_xlim(0, 2000) # Cut off extreme outliers

plt.tight_layout()
plt.savefig('Figure_2_EDA.png')
print("Saved Figure_2_EDA.png!")

