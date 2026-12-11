from run import parser, train, read, dump, ROOT


from argparse import Namespace
from run import load
import traceback


def checked_train(config,directory):
    try:
        return train(Namespace(**config))
    except Exception:
        with (directory/'failures.jsonl').open('a',encoding='utf8') as f:
            import json
            print(json.dumps(dict(config=config,error=traceback.format_exc())),file=f)
        raise


def confirm(screened,records,directory):
    for model in screened:
        unique = {r['run']:r for r in records if r['model']==model}
        candidates = sorted(unique.values(),key=lambda r:(r['BLEU-4'],-r['val_ce']),reverse=True)[:2]
        finalists = []
        for short in candidates:
            cfg = read(ROOT/'results/search'/short['run']/'config.json')
            options = {k:v for k,v in cfg.items() if k not in ('network','data')}
            options.update(mode='confirm',epochs=10)
            path = checked_train(options,directory)
            h = read(path/'history.json')
            b = max(h,key=lambda r:(r['BLEU-4'],-r['val_ce']))
            assert load(path/'best.pt')['epoch']==b['epoch']
            finalists.append(dict(config=options,run=path.name,short_run=short['run'],best=b,
                min_ce=min(r['val_ce'] for r in h),tail_bleu=sum(r['BLEU-4'] for r in h[-3:])/3,
                train_seconds=sum(r['train_seconds'] for r in h),epoch_seconds=sum(r['epoch_seconds'] for r in h),
                peak_bytes=max(r['peak_bytes'] for r in h),parameters=sum(read(path/'parameters.json').values())))
            dump(directory/f'{model}-confirmation.json',finalists)
        near = [r for r in finalists if r['best']['BLEU-4']>=max(t['best']['BLEU-4'] for t in finalists)-.1]
        winner = min(near,key=lambda r:(r['best']['val_ce'],-r['tail_bleu'],r['epoch_seconds']))
        from data import DATA,REV
        dump(directory/f'{model}-frozen.json',dict(selection=winner,formal=dict(winner['config'],mode='full',epochs=50),
            patience=8,seeds=[42,123,2026],revision=REV,tokenizer_sha256=cfg['data'],
            splits={'train':29000,'validation':1014,'test':1000}))


def sweep(a, preparation=False):
    # Each stage changes one variable; both baselines receive identical budgets.
    records = []
    directory = ROOT/'results'/('stage3' if preparation else 'pilot')
    directory.mkdir(parents=True,exist_ok=True)
    screened = {}
    for model in ('E1','E2'):
        config = vars(a).copy()
        config.update(model=model,mode=('search' if preparation else 'pilot'),epochs=3)
        for field,values in [('lr',[.0003,.0005,.001]),('dropout',[.1,.2,.3]),
                             ('smoothing',[0.,.1]),('batch',[64,128])]:
            stage = []
            for value in values:
                from argparse import Namespace
                candidate = dict(config)
                candidate[field] = value
                out = checked_train(candidate,directory)
                best = max(read(out/'history.json'),key=lambda h:(h['BLEU-4'],-h['val_ce']))
                stage.append((best['BLEU-4'],-best['val_ce'],value))
                records.append(dict(model=model,field=field,value=value,run=out.name,**best))
                dump(directory/'search.json',records)
            config[field] = max(stage)[2]
            import matplotlib.pyplot as plt
            plt.plot([str(x[2]) for x in stage],[x[0] for x in stage],'o-')
            plt.xlabel(field)
            plt.ylabel('Validation BLEU-4')
            plt.tight_layout()
            plt.savefig(directory/f'{model}-{field}.png')
            plt.close()
        screened[model] = config
    if preparation:
        confirm(screened,records,directory)
        return
    for model,config in screened.items():
        # Compare the tuned and common settings under the same full budget.
        finalists = []
        for candidate in (dict(vars(a),model=model),config):
            options = dict(candidate,mode='full',epochs=50,seed=42)
            run = train(Namespace(**options))
            best = max(read(run/'history.json'),key=lambda h:(h['BLEU-4'],-h['val_ce']))
            finalists.append((best['BLEU-4'],-best['val_ce'],run,options))
        winner = max(finalists,key=lambda t:t[:2])
        dump(ROOT/'results'/'pilot'/f'{model}-finalist.json',dict(run=winner[2].name,config=winner[3]))
        for seed in (123,2026):
            train(Namespace(**dict(winner[3],seed=seed)))


if __name__=='__main__':
    a = parser().parse_args()
    if a.mode not in ('full','pilot'):
        raise SystemExit('Use full to authorize staged search and training')
    sweep(a,preparation=a.mode=='pilot')
