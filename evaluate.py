"""
Evaluate a trained melody GPT checkpoint (Task 2 / Task 4 metrics).

Loads runs/<name>_best.pt, rebuilds the model by reusing the class definitions
from gpt.py (so gpt.py stays the single source of truth), then reports:

  A. teacher-forced metrics on the validation pieces:
     loss, perplexity, next-token accuracy, accuracy on rests,
     accuracy on held notes (target == previous token) vs changes
  B. statistics of generated melodies compared with real validation melodies:
     rest ratio, P(repeat), note-run-length distribution, interval
     distribution, key consistency, pitch-class histogram
     (Jensen-Shannon divergences to the real distributions)
  C. novelty / memorisation: share of generated n-grams found in the training
     set, and within-melody repetition, with real validation pieces as reference
  D. prompt -> continuation examples (qualitative) and optional MIDI export

Usage (hyperparameters must match the checkpoint):
    python evaluate.py --name baseline
    python evaluate.py --name bigger_dropout --dropout 0.3 --n_layer 4
"""
import argparse
import itertools
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

p = argparse.ArgumentParser()
p.add_argument('--name', default='baseline')
p.add_argument('--gpt_file', default='gpt.py')
p.add_argument('--data', default='inputMelodiesAugmented.txt')
p.add_argument('--split', default='eda_output/split_groups.json')
# must match the training run
p.add_argument('--block_size', type=int, default=256)
p.add_argument('--n_embd', type=int, default=384)
p.add_argument('--n_head', type=int, default=6)
p.add_argument('--n_layer', type=int, default=6)
p.add_argument('--dropout', type=float, default=0.2)
p.add_argument('--use_alibi', action='store_true', help='set if the checkpoint was trained with ALiBi')
# evaluation settings
p.add_argument('--n_gen', type=int, default=100, help='generated sequences')
p.add_argument('--gen_len', type=int, default=400, help='tokens per generated sequence')
p.add_argument('--temperature', type=float, default=1.0)
p.add_argument('--ngram', type=int, default=8)
p.add_argument('--n_prompts', type=int, default=5)
p.add_argument('--prompt_len', type=int, default=32)
p.add_argument('--cont_len', type=int, default=64)
p.add_argument('--n_midi', type=int, default=5)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out_suffix', default='', help='appended to output file names, e.g. _T0.9')
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(args.seed)
np.random.seed(args.seed)

# ------------------------------------------------------------ data (same as gpt.py)
with open(args.data, encoding='utf-8') as f:
    lines = [''.join(l.split()) for l in f.read().splitlines() if l.strip()]
text = '\n'.join(lines) + '\n'
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)
rest_id, nl_id = stoi['R'], stoi['\n']

with open(args.split) as f:
    split = json.load(f)
train_lines = [lines[i] for i in split['train_line_indices']]
val_lines = [lines[i] for i in split['val_line_indices']]
val_data = torch.tensor(encode(''.join(l + '\n' for l in val_lines)), dtype=torch.long)

# ------------------------------------------------------------ rebuild model from gpt.py
block_size, n_embd, n_head, n_layer, dropout = (
    args.block_size, args.n_embd, args.n_head, args.n_layer, args.dropout)
src = open(args.gpt_file, encoding='utf-8').read()
class_code = src[src.index('class Head'):src.index('model = GPTLanguageModel()')]
ns = dict(torch=torch, nn=nn, F=F, device=device, vocab_size=vocab_size,
          block_size=block_size, n_embd=n_embd, n_head=n_head,
          n_layer=n_layer, dropout=dropout, use_alibi=args.use_alibi)
exec(class_code, ns)
model = ns['GPTLanguageModel']().to(device)
ckpt = f'runs/{args.name}_best.pt'
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()
print(f'loaded {ckpt} ({sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params)')

out_prefix = f'runs/{args.name}{args.out_suffix}'
results = {'name': args.name}


# ------------------------------------------------------------ A. teacher-forced metrics
@torch.no_grad()
def teacher_forced(data, batch_size=64):
    n_win = (len(data) - 1) // block_size
    nll = tot = corr = r_tot = r_corr = h_tot = h_corr = c_tot = c_corr = 0
    for b in range(0, n_win, batch_size):
        starts = range(b * block_size, min(b + batch_size, n_win) * block_size, block_size)
        x = torch.stack([data[i:i + block_size] for i in starts]).to(device)
        y = torch.stack([data[i + 1:i + block_size + 1] for i in starts]).to(device)
        logits, _ = model(x)
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               reduction='sum').item()
        pred = logits.argmax(-1)
        ok = pred == y
        tot += y.numel(); corr += ok.sum().item()
        rest = y == rest_id
        r_tot += rest.sum().item(); r_corr += (ok & rest).sum().item()
        held = (y == x) & ~rest          # target repeats the current (non-rest) token
        change = (y != x) & ~rest        # note changes
        h_tot += held.sum().item(); h_corr += (ok & held).sum().item()
        c_tot += change.sum().item(); c_corr += (ok & change).sum().item()
    loss = nll / tot
    return dict(val_loss=loss, val_ppl=math.exp(loss), acc=corr / tot,
                rest_acc=r_corr / max(r_tot, 1), held_note_acc=h_corr / max(h_tot, 1),
                note_change_acc=c_corr / max(c_tot, 1),
                frac_held=h_tot / tot, frac_change=c_tot / tot)


tf = teacher_forced(val_data)
results['teacher_forced'] = tf
print('\n[A] teacher-forced on validation pieces')
for k, v in tf.items():
    print(f'  {k:16s} {v:.4f}')
print(f'  (uniform-guess loss = {math.log(vocab_size):.3f}; '
      f'"copy previous token" accuracy would be ~{tf["frac_held"]:.3f})')


# ------------------------------------------------------------ A2. n-gram baselines
# Simple count-based models (add-k smoothing, trained on the same training pieces) put the
# GPT's validation loss in context: a useful model must clearly beat them.
train_np = np.array(encode(''.join(l + '\n' for l in train_lines)))
val_np = val_data.numpy()


def ngram_loss(order, k=0.05):
    V = vocab_size
    if order == 1:
        c = np.bincount(train_np, minlength=V) + k
        return float(-np.log((c / c.sum())[val_np[1:]]).mean())
    counts = np.zeros((V,) * order)
    np.add.at(counts, tuple(train_np[i:len(train_np) - order + 1 + i] for i in range(order)), 1)
    probs = (counts + k) / (counts.sum(-1, keepdims=True) + k * V)
    return float(-np.log(probs[tuple(val_np[i:len(val_np) - order + 1 + i]
                                     for i in range(order))]).mean())


results['ngram_baselines'] = {f'{o}-gram': ngram_loss(o) for o in range(1, 6)}
print('\n[A2] count-based n-gram baselines (validation loss, add-0.05 smoothing, not tuned)')
for name, v in results['ngram_baselines'].items():
    print(f'  {name}: {v:.3f}')
print(f'  GPT: {tf["val_loss"]:.3f}   uniform guess: {math.log(vocab_size):.3f}')

# ------------------------------------------------------------ generation
@torch.no_grad()
def generate(idx, n_new, temperature=1.0):
    for _ in range(n_new):
        logits, _ = model(idx[:, -block_size:])
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
    return idx


gen_lines = []
start = torch.full((args.n_gen, 1), nl_id, dtype=torch.long, device=device)
gen = generate(start, args.gen_len, args.temperature)
for g in gen:
    for seg in decode(g.tolist()).split('\n'):
        if len(seg) >= 30:               # ignore tiny fragments around end-of-piece tokens
            gen_lines.append(seg)
print(f'\ngenerated {len(gen_lines)} melodies (>=30 tokens) from {args.n_gen} samples')
with open(f'{out_prefix}_generated.txt', 'w') as f:
    f.write('\n'.join(gen_lines) + '\n')

# ------------------------------------------------------------ B. music statistics
PITCHES = ['C', 'c', 'D', 'd', 'E', 'F', 'f', 'G', 'g', 'A', 'a', 'B']
PC = {p: i for i, p in enumerate(PITCHES)}
MAJOR = {0, 2, 4, 5, 7, 9, 11}
INTERVALS = list(range(-5, 7))
RUN_BINS = list(range(1, 9))             # run length 1..7, 8 = "8 or more"


def norm(counter, keys):
    v = np.array([counter.get(k, 0) for k in keys], dtype=float)
    return v / max(v.sum(), 1)


def music_stats(mels):
    tokens = sum(len(m) for m in mels)
    rests = sum(m.count('R') for m in mels)
    same = pairs = 0
    runs, ints, pcs = Counter(), Counter(), Counter()
    keyfit = []
    for m in mels:
        same += sum(a == b for a, b in zip(m, m[1:]))
        pairs += max(len(m) - 1, 0)
        for t, g in itertools.groupby(m):
            if t != 'R':
                runs[min(len(list(g)), 8)] += 1
        notes = [t for t in m if t != 'R']
        pcs.update(notes)
        collapsed = [PC[t] for t, _ in itertools.groupby(notes)]
        for a, b in zip(collapsed, collapsed[1:]):
            d = (b - a) % 12
            ints[d if d <= 6 else d - 12] += 1
        if notes:
            nums = [PC[t] for t in notes]
            keyfit.append(max(np.mean([(n - k) % 12 in MAJOR for n in nums]) for k in range(12)))
    return dict(rest_ratio=rests / tokens, p_repeat=same / max(pairs, 1),
                key_consistency=float(np.mean(keyfit)),
                mean_note_run=sum(k * v for k, v in runs.items()) / max(sum(runs.values()), 1),
                run_hist=norm(runs, RUN_BINS), interval_hist=norm(ints, INTERVALS),
                pitch_hist=norm(pcs, PITCHES))


def js(p_, q_, eps=1e-9):
    p_, q_ = np.asarray(p_) + eps, np.asarray(q_) + eps
    p_, q_ = p_ / p_.sum(), q_ / q_.sum()
    m_ = 0.5 * (p_ + q_)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    return 0.5 * kl(p_, m_) + 0.5 * kl(q_, m_)


real, fake = music_stats(val_lines), music_stats(gen_lines)
results['stats_real_val'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in real.items()}
results['stats_generated'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in fake.items()}
results['js_divergence'] = {k: js(real[k], fake[k]) for k in ('run_hist', 'interval_hist', 'pitch_hist')}

print('\n[B] generated vs real (validation) melodies')
print(f'  {"":20s} {"real":>9s} {"generated":>10s}')
for k in ('rest_ratio', 'p_repeat', 'mean_note_run', 'key_consistency'):
    print(f'  {k:20s} {real[k]:9.3f} {fake[k]:10.3f}')
for k, v in results['js_divergence'].items():
    print(f'  JS divergence {k:14s} {v:.4f}   (0 = identical, 1 = disjoint)')
print('  note: the pitch-class histogram is uniform in real data because of the transposition\n'
      '  augmentation, so interval/run/key statistics are the more informative comparisons.')


# ------------------------------------------------------------ C. novelty
def ngram_set(mels, n):
    return {m[i:i + n] for m in mels for i in range(len(m) - n + 1)}


def novelty(mels, train_set, n):
    total = found = rep = rep_total = 0
    for m in mels:
        grams = [m[i:i + n] for i in range(len(m) - n + 1)]
        seen = set()
        for g in grams:
            total += 1
            found += g in train_set
            rep_total += 1
            rep += g in seen
            seen.add(g)
    return dict(frac_in_train=found / max(total, 1), self_repetition=rep / max(rep_total, 1))


train_set = ngram_set(train_lines, args.ngram)
nov_fake = novelty(gen_lines, train_set, args.ngram)
nov_real = novelty([l[:args.gen_len] for l in val_lines], train_set, args.ngram)  # length-matched to generated
results['novelty'] = {'generated': nov_fake, 'real_val': nov_real, 'ngram': args.ngram}
print(f'\n[C] {args.ngram}-gram novelty (share found in the training set)')
print(f'  generated: {nov_fake["frac_in_train"]:.3f}   real validation (reference): '
      f'{nov_real["frac_in_train"]:.3f}')
print(f'  within-melody repetition: generated {nov_fake["self_repetition"]:.3f}   '
      f'real {nov_real["self_repetition"]:.3f}')
print('  generated >> real reference suggests memorisation; self-repetition >> real suggests looping.')

# ------------------------------------------------------------ C2. control melodies
# What do "bad" melodies score? shuffled = real tokens in random order (same note content,
# no sequence structure); iid = tokens drawn independently from the training frequencies.
rng = np.random.default_rng(args.seed)
freq = Counter(ch for l in train_lines for ch in l)
toks = sorted(freq)
pr = np.array([freq[t] for t in toks], dtype=float)
pr /= pr.sum()
real_trunc = [l[:args.gen_len] for l in val_lines]
controls = {
    'real': real_trunc,
    'generated': gen_lines,
    'shuffled': [''.join(rng.permutation(list(l))) for l in real_trunc],
    'iid': [''.join(rng.choice(toks, size=len(l), p=pr)) for l in gen_lines],
}
cstats = {k: music_stats(v) for k, v in controls.items()}
cnov = {k: novelty(v, train_set, args.ngram) for k, v in controls.items()}
ref = cstats['real']
print('\n[C2] generated melodies vs controls (what a bad model would score)')
print(f'  {"":24s}' + ''.join(f'{k:>11s}' for k in controls))
for m in ('rest_ratio', 'p_repeat', 'mean_note_run', 'key_consistency'):
    print(f'  {m:24s}' + ''.join(f'{cstats[k][m]:11.3f}' for k in controls))
for m in ('run_hist', 'interval_hist'):
    print(f'  JS div. {m:16s}' + ''.join(f'{js(ref[m], cstats[k][m]):11.4f}' for k in controls))
print(f'  {str(args.ngram) + "-gram in train":24s}'
      + ''.join(f'{cnov[k]["frac_in_train"]:11.3f}' for k in controls))
print(f'  {"within-melody repetition":24s}'
      + ''.join(f'{cnov[k]["self_repetition"]:11.3f}' for k in controls))
results['controls'] = {k: dict(
    rest_ratio=cstats[k]['rest_ratio'], p_repeat=cstats[k]['p_repeat'],
    mean_note_run=cstats[k]['mean_note_run'], key_consistency=cstats[k]['key_consistency'],
    js_run=js(ref['run_hist'], cstats[k]['run_hist']),
    js_interval=js(ref['interval_hist'], cstats[k]['interval_hist']),
    frac_in_train=cnov[k]['frac_in_train'], self_repetition=cnov[k]['self_repetition'])
    for k in controls}

# ------------------------------------------------------------ D. prompt -> continuation
print('\n[D] prompt -> continuation examples (saved to file)')
step = max(len(val_lines) // args.n_prompts, 1)
examples = []
for i in range(0, len(val_lines), step):
    if len(examples) >= args.n_prompts:
        break
    line = val_lines[i]
    if len(line) < args.prompt_len + args.cont_len:
        continue
    ctx = torch.tensor([[nl_id] + encode(line[:args.prompt_len])], device=device)
    cont = decode(generate(ctx, args.cont_len, args.temperature)[0, ctx.shape[1]:].tolist())
    truth = line[args.prompt_len:args.prompt_len + args.cont_len]
    examples.append(dict(prompt=line[:args.prompt_len], generated=cont, true=truth))
with open(f'{out_prefix}_prompts.txt', 'w') as f:
    for e in examples:
        f.write(f'prompt   : {e["prompt"]}\ngenerated: {e["generated"]}\ntrue     : {e["true"]}\n\n')
for e in examples[:2]:
    print(f'  prompt   : {e["prompt"]}\n  generated: {e["generated"]}\n  true     : {e["true"]}\n')
results['prompt_examples'] = examples

# ------------------------------------------------------------ optional MIDI export
try:
    import mido

    def to_midi(m, path, step=120, base=60):
        """each token = one 16th note; repeated notes are merged into one held note."""
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        pending = 0
        for t, g in itertools.groupby(m):
            dur = len(list(g)) * step
            if t == 'R':
                pending += dur
            else:
                tr.append(mido.Message('note_on', note=base + PC[t], velocity=80, time=pending))
                tr.append(mido.Message('note_off', note=base + PC[t], velocity=0, time=dur))
                pending = 0
        mid.save(path)

    os.makedirs(f'{out_prefix}_midi', exist_ok=True)
    for i, m in enumerate(gen_lines[:args.n_midi]):
        to_midi(m, f'{out_prefix}_midi/sample_{i}.mid')
    print(f'\nwrote {min(args.n_midi, len(gen_lines))} MIDI files to {out_prefix}_midi/')
except ImportError:
    print('\n(install mido with `pip install mido` to also export generated melodies as MIDI)')

with open(f'{out_prefix}_eval.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nsaved {out_prefix}_eval.json, {out_prefix}_generated.txt, {out_prefix}_prompts.txt')