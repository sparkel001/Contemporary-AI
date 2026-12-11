import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    def read(name):
        return json.loads((path/name).read_text(encoding='utf8'))
    def finish(name):
        plt.tight_layout()
        plt.savefig(path/(name+'.png'),dpi=150)
        plt.close()
    history = read('history.json')
    for keys in [('train_ce','val_ce'),('BLEU-4',),('grad',),('train_seconds','seconds'),('tokens_per_second',)]:
        for k in keys:
            plt.plot([r['epoch'] for r in history],[r[k] for r in history],label=k)
        plt.xlabel('Epoch')
        plt.legend()
        finish(keys[0])
    if (path/'decoding.json').exists():
        rows = read('decoding.json')
        for beam in sorted({r['beam'] for r in rows}):
            group = [r for r in rows if r['beam']==beam]
            plt.plot([r['alpha'] for r in group],[r['BLEU-4'] for r in group],'o-',label=str(beam))
        plt.xlabel('Length penalty')
        plt.ylabel('Validation BLEU-4')
        plt.legend(title='Beam')
        finish('beam')
    if (path/'trace.json').exists():
        import numpy as np
        t = read('trace.json')
        for depth,beam in enumerate(t['steps'],1):
            for ids,raw,normalized in beam:
                plt.scatter(depth,normalized,s=12)
                if len(beam)<=4 and depth<=6:
                    plt.annotate(str(ids[-1]),(depth,normalized),fontsize=7)
        plt.xlabel('Generation step')
        plt.ylabel('Candidate normalized log score (labels: token IDs)')
        finish('candidates')
        if t['weights'] is not None:
            w = np.asarray(t['weights'])
            title = 'Bahdanau attention'
            if w.ndim==3:
                w = w.mean(0)
                title = 'Final decoder cross-attention, mean over heads'
            plt.figure(figsize=(max(6,len(t['source'])*.35),max(4,len(t['target'])*.28)))
            plt.imshow(w,aspect='auto')
            plt.xticks(range(len(t['source'])),t['source'],rotation=90)
            plt.yticks(range(len(t['target'])),t['target'])
            plt.title(title)
            finish('attention')
