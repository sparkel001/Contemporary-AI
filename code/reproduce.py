"""Reproduce the published training or score with the published decoding policies."""
import argparse,gc
from pathlib import Path
import torch
import sentencepiece as sp
from run import ROOT,DATA,train,load,read,rows,split,collate,DEVICE,Translator,DataLoader,dump,now
from metrics import metrics
from bonus_decode import batch_search

def write_groups(folder,records,f1,bounds):
    for index in range(3):
        group=[(r,v) for r,v in zip(records,f1,strict=True) if sum(r['length']>b for b in bounds)==index]
        if group:
            import statistics
            scores=metrics([r['prediction'] for r,_ in group],[r['reference'] for r,_ in group])
            dump(folder/f'test-{index}.json',dict(count=len(group),BERTScore=statistics.mean(v for _,v in group),**scores))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['train','validate','evaluate','plot'])
    p.add_argument('--model',choices=['E1','E2','E3','E4','E6','E7'],required=True)
    p.add_argument('--seed',type=int,choices=[42,123,2026],required=True)
    a=p.parse_args()
    spec=read(Path(__file__).with_name('published_settings.json'))
    cfg=dict(spec[a.model]['training'],seed=a.seed,mode='reproduction')
    torch.backends.cudnn.enabled=spec[a.model]['cudnn_enabled']
    if a.action=='train':
        from data import prepare
        from hashlib import sha256
        prepare()
        assert sha256((DATA/'shared-de-v2.model').read_bytes()).hexdigest()==spec[a.model]['vocab_sha256']
        print(train(argparse.Namespace(**cfg)));return
    folder=ROOT/'results/reproduction'
    runs=list(folder.glob(f'{a.model}-{a.seed}-*/best.pt'))
    if len(runs)!=1:raise ValueError('Expected one completed matching training run')
    f=runs[0]
    ck=load(f)
    assert all(ck['cfg'][k]==v for k,v in cfg.items())
    h=read(f.parent/'history.json');assert len(h)==50 or len(h)-ck['epoch']==8
    from hashlib import sha256
    def digest(path):return sha256(path.read_bytes()).hexdigest()
    assert digest(DATA/'shared-de-v2.model')==spec[a.model]['vocab_sha256']
    if a.action=='validate':
        from bonus_decode import generate,CONFIG,name
        out=f.parent/'validation'
        generate(paths=[f.parent],out=out)
        dump(f.parent/'decoding.json',[read(out/a.model/str(a.seed)/name(w,l)/'metrics.json') for w,l in CONFIG])
        return
    net=Translator(**ck['cfg']['network']).to(DEVICE).eval();net.load_state_dict(ck['net'])
    tok=sp.SentencePieceProcessor(model_proto=(DATA/'shared-de-v2.model').read_bytes())
    stats=read(DATA/'stats.json')
    cap=stats['cap']
    if a.action=='plot':
        from decode import search
        from visualize import plot
        choice=spec[a.model]['decoding']
        src=rows(split('validation').select([0]),tok,cap)[0][0]
        with torch.no_grad():
            ids,steps,w=search(net,src[None].to(DEVICE),cap-1,choice['beam'],choice['alpha'],True)
        dump(f.parent/'trace.json',dict(sample=0,split='validation',seed=a.seed,config=choice,
            source=tok.id_to_piece(src.tolist()),target=tok.id_to_piece(ids),steps=steps,
            weights=None if w is None else w[0].cpu().tolist()))
        plot(f.parent)
        return
    data=rows(split('test',True),tok,cap)
    choice=spec[a.model]['decoding'];out=[]
    start=now()
    for src,_,records in DataLoader(data,32,collate_fn=collate):
        ids=batch_search(net,src.to(DEVICE),cap-1,choice['beam'],choice['alpha'])
        out.extend(dict(r,prediction=tok.decode([x for x in words if x!=2])) for r,words in zip(records,ids))
    dump(f.parent/'test-decoding.json',dict(count=len(out),seconds=now()-start,config=choice))
    del ck,net;gc.collect();torch.cuda.empty_cache()
    pred=[r['prediction'] for r in out];refs=[r['reference'] for r in out]
    from bert_score import score
    P,R,F=score(pred,refs,model_type='microsoft/deberta-large-mnli',lang='en',batch_size=8,verbose=True)
    write_groups(f.parent,out,F.tolist(),stats['bounds'])
    dump(f.parent/'test-translations.json',out)
    dump(f.parent/'selection.json',choice)
    dump(f.parent/'test-all.json',dict(**metrics(pred,refs),BERTScore=F.mean().item(),checkpoint=digest(f)))
if __name__=='__main__':main()
