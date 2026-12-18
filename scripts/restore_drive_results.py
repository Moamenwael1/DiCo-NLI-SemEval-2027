"""Restore only missing result/scorer files to a user-authorized Drive root, never overwrite."""
import argparse, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('drive_root',type=Path);args=p.parse_args()
target=args.drive_root
assert target.is_dir(),f'Create/mount the intended project directory first: {target}'
copied=0; existing=0
def copy(src,dst):
    global copied,existing
    if dst.exists():
        existing+=1;return
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);copied+=1
for folder in (ROOT/'results/ensemble/individual').iterdir():
    dest=target/'results'/folder.name.replace('__','/')
    for f in folder.iterdir():
        if f.is_file():copy(f,dest/f.name)
for f in (ROOT/'evaluation_functions').glob('*'):
    if f.is_file():copy(f,target/'evaluation_functions'/f.name)
copy(ROOT/'resources/dico_nli_colab.zip',target/'dico_nli_colab.zip')
print(f'Copied {copied} missing files; skipped {existing} existing files. No model weights were copied.')
