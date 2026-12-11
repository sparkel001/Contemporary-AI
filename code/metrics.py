from sacrebleu.metrics import BLEU


def rouge(pred, ref):
    a,b = pred.split(),ref.split()
    prev = [0]*(len(b)+1)
    for token in a:
        row = [0]
        for j,other in enumerate(b):
            row.append(prev[j]+1 if token==other else max(row[-1],prev[j+1]))
        prev = row
    return 2*prev[-1]/max(1,len(a)+len(b))


def bert_f1(pred,references):
    from bert_score import score
    _,_,f1 = score(pred,references,model_type='microsoft/deberta-large-mnli',lang='en',verbose=True)
    return f1.cpu()


def metrics(pred, ref, bert=False):
    if not pred or len(pred)!=len(ref):
        raise ValueError('Expected aligned, nonempty corpora')
    result = {f'BLEU-{n}': BLEU(max_ngram_order=n,tokenize='13a',smooth_method='exp').corpus_score(
        pred,[ref]).score for n in (1,2,4)}
    result['ROUGE-L'] = sum(rouge(p,r) for p,r in zip(pred,ref))/len(pred)
    if bert:
        result['BERTScore'] = bert_f1(pred,ref).mean().item()
    return result
