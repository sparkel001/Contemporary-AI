import torch


@torch.no_grad()
def greedy_batch(model, src, limit):
    memory = model.encode(src)
    prefix = src.new_ones((len(src),1))
    finished = torch.zeros(len(src),dtype=torch.bool,device=src.device)
    for _ in range(limit):
        logits,_ = model.decode(prefix,memory)
        token = logits[:,-1,2:].argmax(-1)+2
        token = token.masked_fill(finished,2)
        prefix = torch.cat((prefix,token[:,None]),1)
        finished |= token.eq(2)
        if finished.all():
            break
    result = []
    for ids in prefix[:,1:].tolist():
        result.append(ids[:ids.index(2)+1] if 2 in ids else ids)
    return result


@torch.no_grad()
def search(model, src, limit, beam=1, alpha=0., trace=False):
    encoded = model.encode(src)
    paths = [([1], 0.)]
    history = []
    def rank(pair):
        ids, score = pair
        return score / (((5 + len(ids)-1)/6)**alpha)
    for _ in range(limit):
        pool = []
        for ids, score in paths:
            if ids[-1] == 2:
                pool.append((ids,score))
                continue
            prefix = src.new_tensor([ids])
            logits,_ = model.decode(prefix,encoded)
            logp = logits[0,-1].float().log_softmax(-1)
            logp[:2] = -torch.inf
            if beam == 1:
                tokens = logits[0,-1,2:].argmax().reshape(1) + 2
                values = logp[tokens]
            else:
                values,tokens = logp.topk(beam)
            pool.extend((ids+[token], score+v) for v,token in zip(values.tolist(),tokens.tolist()))
        paths = sorted(pool,key=rank,reverse=True)[:beam]
        if trace:
            history.append([(ids,score,rank((ids,score))) for ids,score in paths])
        if all(ids[-1]==2 for ids,_ in paths):
            break
    ids = paths[0][0]
    weights = None
    if trace:
        _,weights = model.decode(src.new_tensor([ids[:-1]]),encoded)
    return ids[1:],history,weights
