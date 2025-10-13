#split the csv file
import pandas as pd
import random

df = pd.read_csv('mol_tox_pyg/data/new_IC50_all.csv')

df = df.sample(frac=1).reset_index(drop=True)

chunk_size = len(df) // 5
chunks = [df[i:i+chunk_size] for i in range(0, len(df), chunk_size)]

for i, chunk in enumerate(chunks):
    print(f'分割后的数据集 {i+1} 的大小为 {len(chunk)}')

for i, chunk in enumerate(chunks):
    chunk.to_csv(f'{i+1}.csv', index=False)

print("Data split is over.")

