import json
from pathlib import Path
from collections import Counter
import hashlib
import io
import torch
import sentencepiece as sp
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REV = '4589883f3d09d4ef6361784e03f0ead219836469'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def split(name, final=False):
    from datasets import load_dataset
    if name == 'test' and not final:
        raise PermissionError('Test split requires final evaluation')
    filename = {'train':'train', 'validation':'val', 'test':'test'}[name]
    raw = DATA / 'raw' / (filename + '.jsonl')
    if raw.exists():
        expected_hash = {'train':'de8a1bb324fcf14c44b17b2baee60304c9aba9e5f5889da8a955ffffebc71abb',
                         'val':'f23e04140ebb001299365cd1d041da54c6cdd970b6eba64b7124242580f05e52',
                         'test':'0b997c04e05614fdca57c7997bb42822db69b4177d6dc96d80a5a6af8a758588'}
        if hashlib.sha256(raw.read_bytes()).hexdigest()!=expected_hash[filename]:
            raise ValueError(f'{raw.name} differs from pinned Multi30k revision {REV}')
        ds = load_dataset('json', data_files={name:str(raw)}, split=name)
    else:
        ds = load_dataset('bentrevett/multi30k', revision=REV, split=name)
    if not {'de', 'en'}.issubset(ds.column_names):
        raise ValueError(ds.column_names)
    expected_size = {'train':29000,'validation':1014,'test':1000}[name]
    if len(ds)!=expected_size:
        raise ValueError(f'{name} contains {len(ds)} rows, expected {expected_size} at {REV}')
    return ds


def prepare():
    DATA.mkdir(exist_ok=True)
    model = DATA / 'shared-de-v2.model'
    train = split('train')
    if not model.exists():
        lines = (row[lang] for row in train for lang in ('de','en') if row[lang].strip())
        buffer = io.BytesIO()
        sp.SentencePieceTrainer.train(sentence_iterator=lines, model_writer=buffer,
            vocab_size=8000, model_type='bpe', pad_id=0, bos_id=1, eos_id=2, unk_id=3,
            character_coverage=1.0, required_chars='ÄÖÜäöüß', shuffle_input_sentence=False, num_threads=1)
        model.write_bytes(buffer.getvalue())
    tok = sp.SentencePieceProcessor(model_proto=model.read_bytes())
    stats = {}
    lengths = []
    for lang in ('de','en'):
        lens = [len(ids)+2 for ids in tok.encode(list(train[lang]))]
        stats[lang] = dict(sorted(Counter(lens).items()))
        lengths.extend(lens)
        if lang == 'de':
            bounds = [sorted(lens)[len(lens)*i//3] for i in (1,2)]
    cap = sorted(lengths)[int(.995*(len(lengths)-1))]
    dump(DATA/'stats.json',dict(revision=REV, train=len(train), histograms=stats, cap=cap,
         truncated_train={lang:sum(n for length,n in hist.items() if length>cap) for lang,hist in stats.items()},
         bounds=bounds,vocab=tok.vocab_size(), sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
    return tok, cap


def rows(ds, tok, cap):
    result = []
    for i,row in enumerate(ds):
        de,en = [tok.encode(row[k]) for k in ('de','en')]
        src,tgt = [torch.tensor([1]+ids[:cap-2]+[2]) for ids in (de,en)]
        result.append((src,tgt,dict(id=i,source=row['de'],reference=row['en'],length=len(de)+2,
                                    truncated_src=len(de)+2>cap,truncated_tgt=len(en)+2>cap)))
    return result


def collate(batch):
    src,tgt,info = zip(*batch)
    return pad_sequence(src,batch_first=True),pad_sequence(tgt,batch_first=True),info

