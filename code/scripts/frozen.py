"""Frozen E10_1 heads and train-only global statistics; no development cache required."""
import argparse
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import torch
import numpy as np
import engine5 as engine
from phase5_common import FINAL,S,L,LOCK,SPEC,PROC,digest,sha,obj,predictions
from predict5 import fill

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock=obj(LOCK)
    assert digest(SPEC)==lock['config']
    spec=obj(SPEC)['provenance']
    folder=Path('heads')
    stats={}
    for key,record in spec['encoders'].items():
        vectors=[]
        for field in ['mean','std']:
            f=folder/f'{key}_{field}.f32'
            assert digest(f)==record[field+'_sha256']
            vectors.append(torch.from_numpy(np.fromfile(f,dtype='<f4')))
        stats[key]=vectors
    engine.checkpoint=lambda k,s: folder/f'{k}_{s}.pt'
    for s in S:
        model=engine.restore(FINAL,s,spec)
        print('Restored',s,'epoch',spec['heads'][FINAL][str(s)]['epoch'])
    if args.check:
        return
    for key,record in spec['encoders'].items():
        for filename,h in record['files'].items():
            assert digest(Path('cache/models')/key/record['revision']/filename)==h
    manifest=PROC/'test_guids.txt'
    template=Path('data/raw/test_without_label.txt').read_bytes()
    assert digest(manifest)==lock['official_order'] and sha(template)==lock['template']
    ids=manifest.read_text().splitlines()
    root=Path('frozen_test')
    root.mkdir(exist_ok=False)
    engine.run(ids,root,[FINAL],stats,spec)
    p=predictions(root,FINAL,ids)['ensemble']
    data=fill(template,ids,[L[i] for i in p.argmax(1)])
    (root/'test_without_label.txt').write_bytes(data)
    print('SHA-256',sha(data))
    assert sha(data)==lock['files']['phase5_results/official/test_without_label.txt'], 'Output differs from frozen version'

if __name__=='__main__':
    main()
