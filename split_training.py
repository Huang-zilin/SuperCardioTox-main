import pandas as pd
import random

df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')
df_test = df[df['Training.Test']=='Test']
df_train = df[~df['Name'].isin(df_test['Name']) ]

df_train = df_train.sample(frac=1).reset_index(drop=True)

chunk_size = len(df_train) // 5
chunks = [df_train[i:i+chunk_size] for i in range(0, len(df_train), chunk_size)]

for i, chunk in enumerate(chunks):
    print(f'Dataste after splitting {i+1} size is {len(chunk)}')

for i, chunk in enumerate(chunks):
    chunk.to_csv(f'train_{i+1}.csv', index=False)

print("Data split is complete.")