import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MultiHead(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.maps = nn.ModuleList(nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, query, memory, blocked):
        q, k, v = [layer(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for layer, x in zip(self.maps, (query, memory, memory))]
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        weights = scores.masked_fill(blocked[:, None], -torch.inf).softmax(-1)
        output = (self.drop(weights) @ v).transpose(1, 2).flatten(2)
        return self.maps[3](output), weights


class Layer(nn.Module):
    def __init__(self, d, heads, ff, dropout, decoder, pre):
        super().__init__()
        self.attn = MultiHead(d, heads, dropout)
        self.cross = MultiHead(d, heads, dropout) if decoder else None
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(3 if decoder else 2))
        self.drop = nn.Dropout(dropout)
        self.pre = pre

    def forward(self, x, mask, memory=None, source_mask=None):
        weights = None
        for i, norm in enumerate(self.norm):
            z = norm(x) if self.pre else x
            if i == 0:
                update, _ = self.attn(z, z, mask)
            elif self.cross is not None and i == 1:
                update, weights = self.cross(z, memory, source_mask)
            else:
                update = self.ff(z)
            x = x + self.drop(update)
            if not self.pre:
                x = norm(x)
        return x, weights


class Translator(nn.Module):
    def __init__(self, kind, vocab=8000, d=256, hidden=None, ff=512, layers=2, heads=4, dropout=.1):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(vocab, d, padding_idx=0)
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.drop = nn.Dropout(dropout)
        self.rnn = kind in ('E1', 'E3', 'E6')
        if self.rnn:
            h = hidden or (286 if kind == 'E6' else 336)
            cell = nn.LSTM if kind == 'E6' else nn.GRU
            self.enc = cell(d, h, layers, batch_first=True, dropout=dropout)
            self.dec = cell(d + (h if kind == 'E3' else 0), h, layers, batch_first=True, dropout=dropout)
            self.project = nn.Linear(h, d)
            if kind == 'E3':
                self.key = nn.Linear(h, h)
                self.query = nn.Linear(h, h)
                self.energy = nn.Linear(h, 1)
        elif kind == 'E2':
            self.core = nn.Transformer(d, heads, layers, layers, ff, dropout, batch_first=True)
        elif kind in ('E4', 'E7'):
            self.enc, self.dec = [nn.ModuleList(Layer(d, heads, ff, dropout, dec, kind == 'E7')
                                                  for _ in range(layers)) for dec in (False, True)]
            self.enorm, self.dnorm = nn.LayerNorm(d), nn.LayerNorm(d)
        else:
            raise ValueError(kind)

    def position(self, ids):
        x = self.embed(ids)
        freq = torch.arange(0, x.size(-1), 2, device=x.device) / x.size(-1)
        angles = torch.arange(x.size(1), device=x.device)[:, None] * 10000 ** -freq
        return self.drop(x * math.sqrt(x.size(-1)) + torch.stack((angles.sin(), angles.cos()), -1).flatten(1))

    def encode(self, src):
        pad = src.eq(0)
        if self.rnn:
            packed = pack_padded_sequence(self.drop(self.embed(src)), (~pad).sum(1).cpu(),
                                          batch_first=True, enforce_sorted=False)
            out, state = self.enc(packed)
            memory = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))[0]
            return memory, pad, state
        x = self.position(src)
        if self.kind == 'E2':
            x = self.core.encoder(x, src_key_padding_mask=pad)
        else:
            for layer in self.enc:
                x, _ = layer(x, pad[:, None])
            x = self.enorm(x)
        return x, pad, None

    def decode(self, tgt, encoded):
        memory, pad, state = encoded
        weights = None
        if self.rnn:
            x = self.drop(self.embed(tgt))
            if self.kind == 'E3':
                rows, steps = [], []
                keys = self.key(memory)
                for token in x.split(1, 1):
                    scores = self.energy(torch.tanh(keys + self.query(state[-1])[:, None])).squeeze(-1)
                    w = scores.masked_fill(pad, -torch.inf).softmax(-1)[:, None]
                    y, state = self.dec(torch.cat((token, w @ memory), -1), state)
                    rows.append(y)
                    steps.append(w)
                x, weights = torch.cat(rows, 1), torch.cat(steps, 1)
            else:
                x, _ = self.dec(x, state)
            x = self.project(x)
        else:
            x = self.position(tgt)
            causal = torch.ones(tgt.size(1), tgt.size(1), device=tgt.device, dtype=torch.bool).triu(1)
            if self.kind == 'E2':
                x = self.core.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tgt.eq(0),
                                      memory_key_padding_mask=pad)
            else:
                for layer in self.dec:
                    x, weights = layer(x, causal | tgt.eq(0)[:, None], memory, pad[:, None])
                x = self.dnorm(x)
        return nn.functional.linear(x, self.embed.weight, self.bias), weights

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src))[0]

