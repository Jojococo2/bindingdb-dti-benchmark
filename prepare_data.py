from tdc.multi_pred import DTI

# 1. Load the BindingDB dataset
data = DTI(name='BindingDB_Kd')

# 2. Harmonize duplicates
data.harmonize_affinities(mode='mean')

# 3. Extract the clean data
df = data.get_data()
print("Total dataset size:", len(df))
print(df.head())

# 4. Generate Train, Validation, and Test splits
splits = data.get_split(method='cold_split', column_name='Drug', frac=[0.7, 0.1, 0.2])

train_df = splits['train']
valid_df = splits['valid']
test_df = splits['test']

print("Training set size:", len(train_df))
print("Testing set size:", len(test_df))

