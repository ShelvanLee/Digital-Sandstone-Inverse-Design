# Optional numerical replay. All writes go to a fresh output directory.
from pathlib import Path
import argparse, os, subprocess, sys
import numpy as np
def main():
    p=argparse.ArgumentParser(description='Replay the main matched and inverse design cases')
    p.add_argument('output',type=Path)
    p.add_argument('--inputs-only',action='store_true')
    args=p.parse_args()
    code=Path(__file__).resolve().parent
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    names=[]
    with np.load(code.parent/'Specimens.npz') as db:
        for tag in ['B','C','L','BSG','BUG','Parker']:
            ids=[tag+'1',tag+'4']
            np.savez_compressed(out/('img_'+tag+'.npz'),**{n:db[n] for n in ids})
            names.extend(ids)
    if args.inputs_only: return
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('A CUDA PyTorch installation and GPU are required')
    def launch(script,*values):
        subprocess.run([sys.executable,'-B',str(code/(script+'.py')),*values],cwd=out,check=True)
    launch('design',*names)
    launch('refine','2',*names)
    launch('paired',*names)
    launch('confirm77')
    launch('projection',*names)
    launch('energy')
    launch('factorial')
    launch('targets',*names)
    launch('evolve',*names)
if __name__=='__main__': main()
