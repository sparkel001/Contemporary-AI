import argparse
import gc
import hashlib
import json
import random
import time
import platform
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data import ROOT, DATA, prepare, rows, split, collate, dump
from models import Translator
from decode import search,greedy_batch
from metrics import metrics

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def now():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def save(path,value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


@torch.no_grad()
def translate(net, records, tok, cap, beam, alpha, out=None):
    net.eval()
    output = []
    start = now()
    single = records
    if beam==1 and out is None:
        for src,_,infos in DataLoader(records,64,collate_fn=collate):
            batch_ids = greedy_batch(net,src.to(DEVICE),cap-1)
            for ids,info in zip(batch_ids,infos):
                output.append(dict(info,prediction=tok.decode([i for i in ids if i!=2]),tokens=len(ids)))
        single = []
    for src,_,info in single:
        trace = out is not None and info['id']==0
        ids,steps,w = search(net,src[None].to(DEVICE),cap-1,beam,alpha,trace)
        output.append(dict(info,prediction=tok.decode([i for i in ids if i!=2]),tokens=len(ids)))
        if trace:
            dump(out/'trace.json',dict(source=tok.id_to_piece(src.tolist()),target=tok.id_to_piece(ids),
                steps=steps,weights=None if w is None else w[0].cpu().tolist()))
    elapsed = now()-start
    result = metrics([r['prediction'] for r in output],[r['reference'] for r in output])
    result.update(seconds=elapsed,mean_tokens=sum(r['tokens'] for r in output)/len(output))
    return result,output


def epoch(net,loader,opt,scaler,smoothing):
    net.train(opt is not None)
    totals = [0.,0.,0,0.,0]
    for src,tgt,_ in loader:
        src,tgt = src.to(DEVICE),tgt.to(DEVICE)
        gold = tgt[:,1:].reshape(-1)
        count = int(gold.ne(0).sum())
        with torch.set_grad_enabled(opt is not None), torch.autocast(DEVICE.type,enabled=scaler.is_enabled()):
            logits = net(src,tgt[:,:-1]).flatten(0,1)
            loss = F.cross_entropy(logits,gold,ignore_index=0,label_smoothing=smoothing)
            ce = F.cross_entropy(logits.detach(),gold,ignore_index=0)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        if opt:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            totals[3] += float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            scaler.step(opt)
            scaler.update()
        totals[0] += float(ce)*count
        totals[1] += loss.item()*count
        totals[2] += count
        totals[4] += 1
    return totals[0]/totals[2],totals[1]/totals[2],totals[3]/totals[4],totals[2]


def train(a):
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok,cap = prepare()
    tiny = a.mode=='smoke'
    trainset,valset = split('train'),split('validation')
    if tiny:
        trainset,valset = trainset.select(range(16)),valset.select(range(4))
    tr,va = [rows(ds,tok,cap) for ds in (trainset,valset)]
    kw = dict(kind=a.model,vocab=tok.vocab_size(),dropout=a.dropout)
    if tiny:
        kw.update(d=32,hidden=40,ff=64)
    cfg = dict(vars(a),network=kw,data=read(DATA/'stats.json')['sha256'])
    if a.mode=="pilot":
        cfg["pilot_telemetry_version"] = 2
    tag = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    out = ROOT/'results'/a.mode/f'{a.model}-{a.seed}-{tag}'
    out.mkdir(parents=True,exist_ok=True)
    net = Translator(**kw).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2)
    scaler = torch.amp.GradScaler('cuda',enabled=a.amp and DEVICE.type=='cuda')
    dump(out/'preprocessing.json',{s:dict(count=len(rr),src_truncated=sum(r[2]['truncated_src'] for r in rr),
         tgt_truncated=sum(r[2]['truncated_tgt'] for r in rr)) for s,rr in [('train',tr),('validation',va)]})
    history,best,stale = [],(-1.,-float('inf')),0
    last = out/'last.pt'
    if last.exists():
        state = load(last)
        if state['cfg']!=cfg:
            raise ValueError('Configuration changed')
        net.load_state_dict(state['net'])
        for obj,key in [(opt,'opt'),(sched,'sched'),(scaler,'scaler')]:
            obj.load_state_dict(state[key])
        history,best,stale = state['history'],state['best'],state['stale']
        best_file = load(out/'best.pt')
        if best_file['cfg']!=cfg or not (1<=best_file['epoch']<=len(history)+1):
            raise ValueError('Best checkpoint is inconsistent with training history')
        dump(out/'history.json',history)
        torch.set_rng_state(state['rng'])
        if DEVICE.type=='cuda':
            torch.cuda.set_rng_state_all(state['cuda'])
    dump(out/'config.json',cfg)
    dump(out/'parameters.json',{name:p.numel() for name,p in net.named_parameters() if p.requires_grad})
    import importlib.metadata as metadata
    versions = {pkg:metadata.version(pkg) for pkg in ('datasets','sentencepiece','sacrebleu')}
    dump(out/'environment.json',dict(packages=versions,torch=torch.__version__,python=platform.python_version(),
         device=torch.cuda.get_device_name() if DEVICE.type=='cuda' else 'cpu'))
    for i in range(len(history),a.epochs):
        if stale>=8:
            break
        if DEVICE.type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        start = now()
        train_wall_start = time.time()
        lr = opt.param_groups[0]['lr']
        ce,loss,grad,n = epoch(net,DataLoader(tr,a.batch,shuffle=True,collate_fn=collate),opt,scaler,a.smoothing)
        training = now()-start
        train_wall_end = time.time()
        validation_start = now()
        val = epoch(net,DataLoader(va,a.batch,collate_fn=collate),None,scaler,a.smoothing)[0]
        validation_loss_seconds = now()-validation_start
        quality,_ = translate(net,va,tok,cap,1,0)
        key = (quality['BLEU-4'],-val)
        stale = 0 if key>best else stale+1
        if key>best:
            best = key
            save(out/'best.pt',dict(net=net.state_dict(),cfg=cfg,epoch=i+1))
        sched.step(val)
        history.append(dict(cumulative_seconds=sum(h['epoch_seconds'] for h in history)+now()-start,epoch=i+1,train_ce=ce,optimized=loss,val_ce=val,grad=grad,lr=lr,
            train_start_unix=train_wall_start,train_end_unix=train_wall_end,train_seconds=training,train_samples=len(tr),samples_per_second=len(tr)/training,
            validation_loss_seconds=validation_loss_seconds,epoch_seconds=now()-start,tokens_per_second=n/training,
            peak_bytes=torch.cuda.max_memory_allocated() if DEVICE.type=='cuda' else 0,**quality))
        save(last,dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),
             history=history,best=best,stale=stale,cfg=cfg,rng=torch.get_rng_state(),
             cuda=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else []))
        dump(out/'history.json',history)
    return out


def evaluate(path, final):
    checkpoint = load(path/'best.pt')
    if final and checkpoint['cfg']['mode']!='full':
        raise ValueError('Final evaluation requires full training')
    tok,cap = prepare()
    if read(DATA/'stats.json')['sha256']!=checkpoint['cfg']['data']:
        raise ValueError('Tokenizer mismatch')
    net = Translator(**checkpoint['cfg']['network']).to(DEVICE)
    net.load_state_dict(checkpoint['net'])
    if final:
        choice = read(path/'selection.json')
        if choice.get('checkpoint_sha256')!=hashlib.sha256((path/'best.pt').read_bytes()).hexdigest():
            raise ValueError('Selected checkpoint changed; select again on validation')
        scores,preds = translate(net,rows(split('test',True),tok,cap),tok,cap,choice['beam'],choice['alpha'],path)
        dump(path/'test-decoding.json',dict(config=choice,count=len(preds),**scores))
        del net,checkpoint
        gc.collect()
        torch.cuda.empty_cache()
        from metrics import bert_f1
        dump(path/'test-translations.json',preds)
        f1 = bert_f1([r['prediction'] for r in preds],[r['reference'] for r in preds])
        for record,value in zip(preds,f1.tolist()):
            record['bert_f1'] = value
        bounds = read(DATA/'stats.json')['bounds']
        for name,group in [('all',preds)]+[(str(i),[r for r in preds if sum(r['length']>b for b in bounds)==i]) for i in range(3)]:
            if group:
                dump(path/f'test-{name}.json',dict(count=len(group),BERTScore=torch.tensor([r['bert_f1'] for r in group]).mean().item(),**metrics(
                    [r['prediction'] for r in group],[r['reference'] for r in group])))
        dump(path/'test-translations.json',preds)
    else:
        validation = split('validation')
        if checkpoint['cfg']['mode']=='smoke':
            validation = validation.select(range(4))
        va = rows(validation,tok,cap)
        trials = []
        for beam in (1,2,4,8):
            for alpha in ((0,) if beam==1 else (0,.6,1.)):
                score,_ = translate(net,va,tok,cap,beam,alpha)
                trials.append(dict(beam=beam,alpha=alpha,**score))
                dump(path/'decoding.json',trials)
        choice = max(trials,key=lambda t:t['BLEU-4'])
        choice = dict(choice,checkpoint_sha256=hashlib.sha256((path/'best.pt').read_bytes()).hexdigest())
        dump(path/'selection.json',choice)
        _,base = translate(net,va,tok,cap,1,0)
        beam_choice = max((t for t in trials if t['beam']>1),key=lambda t:t['BLEU-4'])
        _,selected = translate(net,va,tok,cap,beam_choice['beam'],beam_choice['alpha'],path)
        from metrics import rouge
        examples = {'improved':[], 'tied':[], 'worse':[]}
        for a,b in zip(base,selected):
            delta = rouge(b['prediction'],b['reference'])-rouge(a['prediction'],a['reference'])
            category = 'improved' if delta>0 else 'worse' if delta<0 else 'tied'
            examples[category].append(dict(id=a['id'],source=a['source'],reference=a['reference'],
                greedy=a['prediction'],selected=b['prediction'],delta=delta))
        dump(path/'validation-decoding-cases.json',dict(beam_config=beam_choice,cases=examples))


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','pilot','full','select','evaluate','visualize'])
    p.add_argument('--model',default='E1',choices=['E1','E2','E3','E4','E6','E7'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int)
    p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--smoothing',type=float,default=0.)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--amp',action='store_true')
    p.add_argument('--run')
    return p


if __name__=='__main__':
    a = parser().parse_args()
    if a.mode in ('evaluate','select'):
        evaluate(Path(a.run),a.mode=='evaluate')
    elif a.mode=='visualize':
        from visualize import plot
        plot(Path(a.run))
    else:
        a.epochs = a.epochs or dict(full=50,pilot=3,smoke=3)[a.mode]
        try:
            print(train(a))
        except torch.OutOfMemoryError as exc:
            raise SystemExit('Out of GPU memory. Select a smaller batch as a new configuration; completed epochs are saved.') from exc
