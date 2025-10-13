import sys
sys.path.append('/home/li/.conda/envs/li/lib/python3.7/site-packages')
from rdkit import Chem
from rdkit.Chem import Draw


smis=["CCO"]


mols = []
for smi in smis:
    mol = Chem.MolFromSmiles(smi)
    mols.append(mol)

for j in range(1):
    print(j)
    mols[j] = mols[j*50:(j+1)*50]
    # output picture
    try:
        img = Draw.MolsToGridImage(mols[j], molsPerRow=5, subImgSize=(300, 300))
        img.save('mol_tox_pyg/data/'+str(j)+'.png')
    except:
        print("第"+str(j)+"张图片显示不出来")

