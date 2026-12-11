import sys,hashlib,statistics as st
from pathlib import Path
import torch
import sentencepiece as sp
from run import ROOT,DATA,read,load,dump,now,DEVICE,Translator,DataLoader,collate,rows,split
from decode import greedy_batch,search
from metrics import metrics
OUT=ROOT/'results/bonus_decoding'
CONFIG=[(1,0),(2,0),(4,0),(8,0),(2,.6),(2,1),(4,.6),(4,1),(8,.6),(8,1)]
def name(w,a):return f'beam{w}-alpha{a:g}'

@torch.no_grad()
def batch_search(net,src,limit,width,alpha):
    if width==1:return greedy_batch(net,src,limit)
    memory,pad,state=net.encode(src)
    n=len(src)
    ids=src.new_ones(n,1,1)
    raw=torch.zeros(n,1,device=src.device,dtype=torch.float64)
    lengths=torch.zeros_like(raw)
    done=torch.zeros_like(raw,dtype=torch.bool)
    batch=torch.arange(n,device=src.device)[:,None]
    for step in range(limit):
        k=ids.shape[1]
        enc=(memory,pad,state) if step==0 else expanded
        logits,_=net.decode(ids.flatten(0,1),enc)
        scores=logits[:,-1].float().log_softmax(-1)
        scores[:,:2]=-torch.inf
        values,tokens=scores.topk(width)
        values=values.reshape(n,k,width).masked_fill(done[:,:,None],-torch.inf)
        tokens=tokens.reshape(n,k,width)
        values[:,:,0]=torch.where(done,0.,values[:,:,0])
        tokens[:,:,0]=torch.where(done,2,tokens[:,:,0])
        sums=raw[:,:,None]+values
        newlen=lengths+(~done)
        ranks=sums/(((5+newlen[:,:,None])/6)**alpha)
        which=ranks.flatten(1).argsort(dim=1,descending=True,stable=True)[:,:width]
        parents=which//width
        token=tokens.flatten(1).gather(1,which)
        ids=torch.cat((ids[batch,parents],token[:,:,None]),2)
        done=done[batch,parents]|token.eq(2)
        raw=sums.flatten(1).gather(1,which)
        lengths=newlen[batch,parents]
        if done.all():break
        if step==0:
            expanded=(memory.repeat_interleave(width,0),pad.repeat_interleave(width,0),
                      tuple(s.repeat_interleave(width,1) for s in state) if isinstance(state,tuple) else (None if state is None else state.repeat_interleave(width,1)))
    return [x[:int(l)] for x,l in zip(ids[:,0,1:].tolist(),lengths[:,0].tolist())]

def generate(final=False,selection=None, paths=None, out=None):
    out=out or (ROOT/"results/final_test" if final else OUT)
    tok=sp.SentencePieceProcessor(model_proto=(DATA/'shared-de-v2.model').read_bytes())
    cap=read(DATA/'stats.json')['cap']
    va=rows(split('test',final=True) if final else split('validation'),tok,cap)
    assert len(va)==(1000 if final else 1014) and DEVICE.type=='cuda'
    if paths is None:
        paths=sorted((ROOT/'results/bonus_full').glob('E*-*'))
        assert len(paths)==12
    if final:
        paths+=sorted((ROOT/'results/full').glob('E[12]-*'))
        assert len(paths)==18 and selection is not None
    for p in paths:
        ck=load(p/'best.pt')
        cfg=ck['cfg'];model=cfg['model'];seed=cfg['seed']
        assert cfg['data']==hashlib.sha256((DATA/'shared-de-v2.model').read_bytes()).hexdigest()
        torch.backends.cudnn.enabled=model not in ('E1','E3','E6')
        net=Translator(**cfg['network']).to(DEVICE).eval()
        net.load_state_dict(ck['net'])
        signature=hashlib.sha256((p/'best.pt').read_bytes()).hexdigest()
        # Validate the vectorized frontier against the project's scalar reference.
        configs=CONFIG
        if final:
            choice=selection[model]
            assert choice["checkpoints"][str(seed)]==signature
            configs=[(choice["beam"],choice["alpha"])]
        src=collate(va[:2])[0].to(DEVICE)
        for w,a in configs:
            if final:break
            expected=[search(net,x[None],cap-1,w,a)[0] for x in src]
            actual=batch_search(net,src,cap-1,w,a)
            assert actual==expected,(p.name,w,a,actual,expected)
        print(p.name,'reference checks passed',flush=True)
        for w,a in configs:
            folder=out/model/str(seed)/name(w,a)
            if (folder/'metrics.json').exists():
                saved=read(folder/'metrics.json')
                assert saved['checkpoint_sha256']==signature and saved['n']==len(va)
                prior=read(folder/'translations.json')
                assert len(prior)==len(va) and all((s['id'],s['reference'])==(r[2]['id'],r[2]['reference']) for s,r in zip(prior,va))
                continue
            samples=[]
            start=now()
            for src,_,infos in DataLoader(va,32,collate_fn=collate):
                batch=batch_search(net,src.to(DEVICE),cap-1,w,a)
                for ids,info in zip(batch,infos):
                    samples.append(dict(info,ids=ids,prediction=tok.decode([i for i in ids if i!=2])))
            seconds=now()-start
            for s in samples:
                ids=s['ids']; eos=bool(ids and ids[-1]==2)
                n=len(ids)-int(eos); ref=len(tok.encode(s['reference']))
                words=s['prediction'].split();grams=list(zip(words,words[1:],words[2:]))
                s.update(length_out=n,length_ref=ref,repeat=len(set(grams))<len(grams),empty=n==0,
                         early=eos and n<.5*ref,long_output=n>1.5*ref,limit_without_eos=not eos)
                assert all(i>=2 for i in ids) and 2 not in ids[:-1] and len(ids)<=cap-1
            assert [r['id'] for r in samples]==list(range(len(va)))
            score=metrics([s['prediction'] for s in samples],[s['reference'] for s in samples])
            counts={k:sum(s[k] for s in samples) for k in ('repeat','empty','early','long_output','limit_without_eos')}
            counts['abnormal']=sum(any(s[k] for k in ('repeat','empty','early','long_output','limit_without_eos')) for s in samples)
            meta=dict(split='test' if final else 'validation',model=model,seed=seed,strategy=name(w,a),beam=w,alpha=a,checkpoint=str((p/'best.pt').relative_to(ROOT)),
                checkpoint_sha256=signature,epoch=ck['epoch'],tokenizer_sha256=cfg['data'],limit=cap-1,n=len(samples),
                seconds=seconds,ms_sentence=1000*seconds/len(samples),length=st.mean(s['length_out'] for s in samples),
                ratio=sum(s['length_out'] for s in samples)/sum(s['length_ref'] for s in samples),**score,**counts)
            dump(folder/'translations.json',samples)
            dump(folder/'metrics.json',meta)
            print(model,seed,w,a,round(score['BLEU-4'],3),round(seconds,1),flush=True)
if __name__=='__main__':generate()
