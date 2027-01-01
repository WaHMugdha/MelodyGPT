"""
Task 5 (part 2): what has the model learned about timing, pitch and era?

A. Behavioural: how well does the model predict each piece (mean next-token loss), and does
   that depend on the piece's year? Spearman correlation, a regression that controls for
   length / repetitiveness / rest ratio, and a loss-by-decade table and figure.

B. Token-level linear probes on the hidden state at individual positions, at every depth,
   for a trained and an untrained network of the same architecture:
     * next token is a rest            (timing)
     * next token repeats the current  (timing: is the note being held?)
     * the key (root of the best-fitting major scale) of the whole piece   (pitch / tonality)
     * the pitch class k steps back, k = 0,1,2,4,8      (how far back is pitch remembered?)
   Cross-validation is grouped by piece, so the 5 transposed copies never straddle folds.

Usage (project folder, venv active; hyperparameters must match the checkpoint):
    python task5_behaviour.py --name base_s1
    python task5_behaviour.py --name final_rt_lr1e-3_s1
    add --use_alibi for ALiBi checkpoints
Needs: piece_years.csv, runs/<name>_best.pt, scikit-learn, scipy, matplotlib
"""
import argparse
import csv
import json
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

p = argparse.ArgumentParser()
p.add_argument('--name', default='base_s1')
p.add_argument('--gpt_file', default='gpt.py')
p.add_argument('--data', default='inputMelodiesAugmented.txt')
p.add_argument('--years', default='piece_years.csv')
p.add_argument('--split', default='eda_output/split_groups.json')
p.add_argument('--block_size', type=int, default=256)
p.add_argument('--n_embd', type=int, default=384)
p.add_argument('--n_head', type=int, default=6)
p.add_argument('--n_layer', type=int, default=6)
p.add_argument('--dropout', type=float, default=0.2)
p.add_argument('--use_alibi', action='store_true')
p.add_argument('--n_orig', type=int, default=365)
p.add_argument('--which', choices=['val', 'all'], default='val',
               help='pieces used for the token-level probes (val = pieces the model never trained on)')
p.add_argument('--max_samples', type=int, default=6000)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
block_size, n_embd, n_head, n_layer, dropout = (
    args.block_size, args.n_embd, args.n_head, args.n_layer, args.dropout)
N = args.n_orig
rng = np.random.default_rng(args.seed)

# ------------------------------------------------------------ data
lines = [''.join(l.split()) for l in open(args.data, encoding='utf-8').read().splitlines() if l.strip()]
text = '\n'.join(lines) + '\n'
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
nl_id, rest_id = stoi['\n'], stoi['R']
CHROM = 'CcDdEFfGgAaB'
K = {c: i for i, c in enumerate(CHROM)}
MAJOR = {0, 2, 4, 5, 7, 9, 11}
pc_of_id = np.full(vocab_size, -1)
for c, i in K.items():
    pc_of_id[stoi[c]] = i
pc_of_id[rest_id] = 12                                   # class 12 = rest

years_by_piece = {int(r['piece_id']): int(r['year']) for r in csv.DictReader(open(args.years))
                  if r['year'] != ''}
assert len(years_by_piece) == N
piece_of = np.arange(len(lines)) % N
year = np.array([years_by_piece[q] for q in piece_of], dtype=float)
split = json.load(open(args.split))
val_pieces = {i % N for i in split['val_line_indices']}
is_val_piece = np.isin(piece_of, list(val_pieces))

# ------------------------------------------------------------ model (classes from gpt.py)
src = open(args.gpt_file, encoding='utf-8').read()
class_code = src[src.index('class Head'):src.index('model = GPTLanguageModel()')]
ns = dict(torch=torch, nn=nn, F=F, device=device, vocab_size=vocab_size, block_size=block_size,
          n_embd=n_embd, n_head=n_head, n_layer=n_layer, dropout=dropout, use_alibi=args.use_alibi)
exec(class_code, ns)


def build(trained):
    torch.manual_seed(0)
    m = ns['GPTLanguageModel']().to(device)
    if trained:
        m.load_state_dict(torch.load(f'runs/{args.name}_best.pt', map_location=device))
    return m.eval()


# ============================================================ A. loss per piece vs year
@torch.no_grad()
def piece_losses(model):
    out = np.zeros(len(lines))
    for li, line in enumerate(lines):
        ids = [nl_id] + encode(line)
        nll, cnt = 0.0, 0
        for s in range(0, len(ids) - 1, block_size):
            seg = ids[s:s + block_size + 1]
            if len(seg) < 2:
                break
            x = torch.tensor([seg[:-1]], device=device)
            y = torch.tensor([seg[1:]], device=device)
            logits, _ = model(x)
            nll += F.cross_entropy(logits[0], y[0], reduction='sum').item()
            cnt += y.numel()
        out[li] = nll / cnt
    return out


trained = build(True)
print('scoring every melody ...')
loss_line = piece_losses(trained)
loss_piece = loss_line.reshape(-1, N).mean(0)              # average over the 5 transposed copies
yr = np.array([years_by_piece[q] for q in range(N)], dtype=float)
val_mask = np.isin(np.arange(N), list(val_pieces))

L0 = lines[:N]
feat = np.column_stack([
    np.log([len(l) for l in L0]),
    [sum(a == b for a, b in zip(l, l[1:])) / max(len(l) - 1, 1) for l in L0],
    [l.count('R') / len(l) for l in L0]])
feat = (feat - feat.mean(0)) / feat.std(0)


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ beta
    s2 = res @ res / (len(y) - X1.shape[1])
    return beta, np.sqrt(np.diag(s2 * np.linalg.inv(X1.T @ X1)))


print('\n[A] piece loss vs year')
rows_a = []
for label, m in (('all pieces', np.ones(N, bool)), ('training pieces', ~val_mask),
                 ('validation pieces', val_mask)):
    rho, pv = spearmanr(yr[m], loss_piece[m])
    x_year = (yr[m] - 1985) / 10                            # decades from 1985
    b0, se0 = ols(x_year[:, None], loss_piece[m])
    b1, se1 = ols(np.column_stack([x_year, feat[m]]), loss_piece[m])
    print(f'  {label:18s} n={m.sum():3d}  mean loss {loss_piece[m].mean():.3f}  '
          f'Spearman(year, loss) = {rho:+.3f} (p={pv:.3g})')
    print(f'  {"":18s} slope per decade: {b0[1]:+.4f} +- {se0[1]:.4f} raw; '
          f'{b1[1]:+.4f} +- {se1[1]:.4f} controlling for length, repetition, rest ratio')
    rows_a.append(dict(subset=label, n=int(m.sum()), mean_loss=loss_piece[m].mean(), spearman=rho,
                       p_value=pv, slope_per_decade_raw=b0[1], slope_se_raw=se0[1],
                       slope_per_decade_ctrl=b1[1], slope_se_ctrl=se1[1]))

decades = np.arange(1950, 2030, 10)
print('\n  mean piece loss by decade (training pieces | validation pieces)')
for d in decades:
    m = (yr >= d) & (yr < d + 10)
    t_, v_ = m & ~val_mask, m & val_mask
    f = lambda mm: f'{loss_piece[mm].mean():.3f} (n={mm.sum()})' if mm.sum() else '   -   '
    print(f'    {d}s   {f(t_):16s}  {f(v_)}')

with open(f'runs/{args.name}_task5_piece_loss.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['piece_id', 'year', 'is_val_piece', 'loss'])
    for q in range(N):
        w.writerow([q, int(yr[q]), int(val_mask[q]), round(float(loss_piece[q]), 5)])

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(yr[~val_mask], loss_piece[~val_mask], s=12, c='tab:blue', alpha=.5, label='training pieces')
ax.scatter(yr[val_mask], loss_piece[val_mask], s=22, c='tab:red', label='validation pieces')
dm = [(d + 4.5, loss_piece[(yr >= d) & (yr < d + 10)].mean()) for d in decades if ((yr >= d) & (yr < d + 10)).any()]
ax.plot(*zip(*dm), 'k-o', label='decade mean (all pieces)')
ax.set_xlabel('year')
ax.set_ylabel('mean next-token loss of the piece')
ax.set_title('How predictable is each piece, by year?')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'runs/{args.name}_task5_loss_by_year.png', dpi=150)

# ============================================================ B. token-level probes
sel_lines = np.flatnonzero(is_val_piece) if args.which == 'val' else np.arange(len(lines))


def line_key(line):
    nums = [K[c] for c in line if c != 'R']
    return max(range(12), key=lambda k: np.mean([(n - k) % 12 in MAJOR for n in nums]))


MEM_K = (0, 1, 2, 4, 8)


@torch.no_grad()
def collect(model):
    acts = {}
    hooks = [model.token_embedding_table.register_forward_hook(lambda m, i, o: acts.__setitem__(0, o))]
    for k, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(lambda m, i, o, k=k: acts.__setitem__(k + 1, o)))
    H = [[] for _ in range(n_layer + 1)]
    for li in sel_lines:
        ids = [nl_id] + encode(lines[li])
        x = torch.tensor([ids[:block_size]], device=device)
        model(x)
        T = x.shape[1]
        ts = [t for t in range(32, T, 4) if t + 1 < len(ids)]
        for l in range(n_layer + 1):
            H[l].append(acts[l][0, ts].float().cpu().numpy())
    for h in hooks:
        h.remove()
    return [np.concatenate(h) for h in H]


# targets do not depend on the model, so build them once
tg = {name: [] for name in ['next_is_rest', 'next_held', 'key'] + [f'pitch_t-{k}' for k in MEM_K]}
groups, hists = [], []
for li in sel_lines:
    ids = [nl_id] + encode(lines[li])
    T = min(len(ids), block_size)
    key = line_key(lines[li])
    for t in range(32, T, 4):
        if t + 1 >= len(ids):
            continue
        tg['next_is_rest'].append(int(ids[t + 1] == rest_id))
        tg['next_held'].append(int(ids[t + 1] == ids[t]))
        tg['key'].append(key)
        for k in MEM_K:
            tg[f'pitch_t-{k}'].append(int(pc_of_id[ids[t - k]]))
        prefix = pc_of_id[ids[1:t + 1]]
        prefix = prefix[(prefix >= 0) & (prefix < 12)]            # notes only (no rests)
        hists.append(np.bincount(prefix, minlength=12) / max(len(prefix), 1))
        groups.append(piece_of[li])
tg = {k: np.array(v) for k, v in tg.items()}
groups = np.array(groups)
hists = np.array(hists)
n_all = len(groups)
sub = np.sort(rng.choice(n_all, size=min(args.max_samples, n_all), replace=False))
print(f'\n[B] token-level probes on {args.which} pieces: {len(sub)} sampled positions '
      f'from {len(np.unique(groups))} pieces')


def probe(X, y, g):
    gkf = GroupKFold(n_splits=5)
    pred = np.empty(len(y), dtype=y.dtype)
    maj = np.empty(len(y), dtype=y.dtype)
    for tr, te in gkf.split(X, y, g):
        vals, cnts = np.unique(y[tr], return_counts=True)
        maj[te] = vals[np.argmax(cnts)]
        if len(vals) == 1:
            pred[te] = vals[0]
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return dict(acc=float((pred == y).mean()), bal_acc=float(balanced_accuracy_score(y, pred)),
                majority=float((maj == y).mean()))


rows_b = []
for model_name, model in (('trained', trained), ('untrained', build(False))):
    H = [h[sub] for h in collect(model)]
    for target in ['next_is_rest', 'next_held', 'key']:
        for l in range(n_layer + 1):
            r = probe(H[l], tg[target][sub], groups[sub])
            rows_b.append(dict(model=model_name, target=target, layer=l, **r))
            print(f'  {model_name:9s} {target:13s} depth {l}: acc {r["acc"]:.3f}  '
                  f'bal.acc {r["bal_acc"]:.3f}  majority {r["majority"]:.3f}')
    for k in MEM_K:
        for l in sorted({0, n_layer // 2, n_layer}):
            r = probe(H[l], tg[f'pitch_t-{k}'][sub], groups[sub])
            rows_b.append(dict(model=model_name, target=f'pitch_t-{k}', layer=l, **r))
            print(f'  {model_name:9s} pitch_t-{k} depth {l}: acc {r["acc"]:.3f}  majority {r["majority"]:.3f}')

r = probe(hists[sub], tg['key'][sub], groups[sub])
hand_key_acc = r['acc']
rows_b.append(dict(model='handcrafted', target='key', layer=-1, **r))
print(f'  handcrafted key (pitch-class histogram of the context): acc {r["acc"]:.3f}')

with open(f'runs/{args.name}_task5_token_probes.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_b[0].keys()))
    w.writeheader()
    w.writerows(rows_b)
with open(f'runs/{args.name}_task5_loss_vs_year.json', 'w') as fh:
    json.dump(rows_a, fh, indent=2, default=float)

# ------------------------------------------------------------ figures
get = lambda mdl, tgt, key: [r[key] for r in rows_b if r['model'] == mdl and r['target'] == tgt]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (tgt, key, title) in zip(axes, [('next_is_rest', 'bal_acc', 'next token is a rest (balanced acc.)'),
                                        ('next_held', 'bal_acc', 'next token repeats the current (balanced acc.)'),
                                        ('key', 'acc', 'key of the piece (12 classes, acc.)')]):
    ax.plot(range(n_layer + 1), get('trained', tgt, key), 'o-', label='trained')
    ax.plot(range(n_layer + 1), get('untrained', tgt, key), 's--', label='untrained')
    base = 0.5 if key == 'bal_acc' else get('trained', tgt, 'majority')[0]
    ax.axhline(base, color='gray', ls=':', label='chance / majority')
    if tgt == 'key':
        ax.axhline(hand_key_acc, color='g', ls=':', label='context pitch histogram')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('depth')
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'runs/{args.name}_task5_token_probes.png', dpi=150)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for l, col in zip(sorted({0, n_layer // 2, n_layer}), ['tab:green', 'tab:orange', 'tab:blue']):
    for mdl, ls in (('trained', '-'), ('untrained', '--')):
        ys = [[r['acc'] for r in rows_b if r['model'] == mdl and r['target'] == f'pitch_t-{k}'
               and r['layer'] == l][0] for k in MEM_K]
        ax.plot(MEM_K, ys, ls, color=col, marker='o', label=f'{mdl}, depth {l}')
maj = [r['majority'] for r in rows_b if r['model'] == 'trained' and r['target'] == 'pitch_t-0'][0]
ax.axhline(maj, color='gray', ls=':', label='majority')
ax.set_xlabel('k (steps back)')
ax.set_ylabel('accuracy decoding the pitch class k steps back')
ax.set_title('How far back is pitch remembered?')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'runs/{args.name}_task5_pitch_memory.png', dpi=150)
print(f'\nsaved runs/{args.name}_task5_*.csv/.json/.png')