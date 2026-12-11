"""Compare aligned runs. Labels denote screening rules, not human judgments."""
import argparse
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import dump,DATA
from metrics import rouge


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def analyze(paths,out):
    out.mkdir(exist_ok=True,parents=True)
    runs = [(p,read(p/'config.json'),read(p/'history.json')) for p in paths]
    for field in ('train_ce','val_ce','grad','BLEU-4','train_seconds','seconds'):
        for p,c,h in runs:
            plt.plot([r['epoch'] for r in h],[r[field] for r in h],label=p.name)
        plt.xlabel('Epoch')
        plt.ylabel(field)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out/(field+'.png'))
        plt.close()
    groups = {}
    outputs = {}
    for p,c,_ in runs:
        if not (p/'test-all.json').exists():
            continue
        pred = read(p/'test-translations.json')
        outputs[p.name] = (c['model'],pred)
        cfg = {k:v for k,v in c.items() if k!='seed'}
        key = json.dumps([cfg,read(p/'selection.json')['beam'],read(p/'selection.json')['alpha']],sort_keys=True)
        groups.setdefault(key,{})[c['seed']] = read(p/'test-all.json')
        for metric in ('BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERTScore'):
            buckets = ['all','0','1','2']
            vals = [read(p/f'test-{b}.json')[metric] if (p/f'test-{b}.json').exists() else None for b in buckets]
            plt.figure(metric)
            plt.plot(buckets,vals,'o-',label=p.name)
    if outputs:
        for name in plt.get_figlabels():
            plt.figure(name)
            plt.ylabel(name)
            plt.xlabel('Source length group')
            plt.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(out/(name+'-groups.png'))
            plt.close()
    for field,label in [('train_seconds','Total training seconds'),('decode','Test sentences per second')]:
        labels,values = [],[]
        for p,c,h in runs:
            if field=='decode':
                if not (p/'test-decoding.json').exists():
                    continue
                timing = read(p/'test-decoding.json')
                value = timing['count']/timing['seconds']
            else:
                value = sum(row[field] for row in h)
            labels.append(p.name)
            values.append(value)
        if labels:
            plt.barh(labels,values)
            plt.xlabel(label)
            plt.tight_layout()
            plt.savefig(out/(field+'-comparison.png'))
            plt.close()
    summary = {}
    for key,scores in groups.items():
        summary[key] = {}
        for metric in ('BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERTScore'):
            vals = [r[metric] for r in scores.values()]
            summary[key][metric] = dict(seeds=list(scores),mean=statistics.mean(vals),
                sample_sd=statistics.stdev(vals) if len(vals)>1 else None)
    dump(out/'summary.json',summary)
    bounds = read(DATA/'stats.json')['bounds']
    for name,(model,pred) in outputs.items():
        cases = {k:[] for k in ('short_long_sentence','repeat_trigram','low_overlap','early_stop')}
        for r in pred:
            words = r['prediction'].split()
            ref = r['reference'].split()
            grams = list(zip(words,words[1:],words[2:]))
            flags = (r['length']>bounds[-1] and len(words)<.65*len(ref),len(set(grams))<len(grams),
                     rouge(r['prediction'],r['reference'])<.2,len(words)<=2 and len(ref)>=6)
            for k,v in zip(cases,flags):
                if v:
                    cases[k].append(r['id'])
        dump(out/(name+'-cases.json'),cases)
        if model=='E1':
            for other,(kind,right) in outputs.items():
                if kind not in ('E2','E3'):
                    continue
                if [(r['id'],r['reference']) for r in pred]!=[(r['id'],r['reference']) for r in right]:
                    raise ValueError('Unaligned translations')
                gain,loss = [],[]
                for a,b in zip(pred,right):
                    diff = rouge(b['prediction'],a['reference'])-rouge(a['prediction'],a['reference'])
                    if abs(diff)>=.2:
                        (gain if diff>0 else loss).append(dict(id=a['id'],delta=diff))
                dump(out/(name+'-vs-'+other+'.json'),dict(improved=gain,worse=loss))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    analyze(a.runs,a.out)
