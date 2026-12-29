"""
Task 5 (part 1): does the model's internal representation encode the ERA of a piece?

For every melody (all 5 transposed copies of each of the 365 pieces) we average the
hidden states over all tokens, at every depth (token embedding, after block 1..n_layer).
Then, for each depth:
  * a linear probe predicts the decade (classification) and the year (regression),
    with 5-fold cross-validation GROUPED BY PIECE (copies of a piece never straddle folds)
  * PCA scatter plots coloured by decade
Controls, so the numbers can be interpreted:
  * majority-class / predict-the-mean baselines
  * the same probe on an UNTRAINED model with the same architecture
  * the same probe on simple hand-made features (length, rest ratio, intervals, ...)
  * the same probe with decade labels shuffled across pieces

Usage (project folder, venv active; hyperparameters must match the checkpoint):
    python task5_probe.py --name base_s1
    python task5_probe.py --name alibi_bs256_s1 --use_alibi
Needs: piece_years.csv (from match_files.py), runs/<name>_best.pt, scikit-learn, matplotlib
    pip install scikit-learn
"""
import argparse
import csv
import itertools
import json

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
p.add_argument('--shuffles', type=int, default=3)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
block_size, n_embd, n_head, n_layer, dropout = (
    args.block_size, args.n_embd, args.n_head, args.n_layer, args.dropout)
N = args.n_orig

# ------------------------------------------------------------ data
lines = [''.join(l.split()) for l in open(args.data, encoding='utf-8').read().splitlines() if l.strip()]
text = '\n'.join(lines) + '\n'
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
nl_id = stoi['\n']

years_by_piece = {}
for r in csv.DictReader(open(args.years)):
    if r['year'] != '':
        years_by_piece[int(r['piece_id'])] = int(r['year'])
assert len(years_by_piece) == N, 'every piece needs a year (run match_files.py)'
piece_of = np.arange(len(lines)) % N                       # line p + 365*b is piece p
year = np.array([years_by_piece[q] for q in piece_of], dtype=float)
decade = (year // 10 * 10).astype(int)
split = json.load(open(args.split))
val_pieces = {i % N for i in split['val_line_indices']}
is_val_piece = np.isin(piece_of, list(val_pieces))
print(f'{len(lines)} melodies, {N} pieces, decades: {dict(zip(*np.unique(decade[:N], return_counts=True)))}')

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


@torch.no_grad()
def embed(model):
    """mean hidden state per melody at each depth -> (n_layer + 1, n_melodies, n_embd)"""
    acts = {}
    hooks = [model.token_embedding_table.register_forward_hook(
        lambda m, i, o: acts.__setitem__(0, o))]
    for k, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(lambda m, i, o, k=k: acts.__setitem__(k + 1, o)))
    out = np.zeros((n_layer + 1, len(lines), n_embd), dtype=np.float32)
    for li, line in enumerate(lines):
        ids = [nl_id] + encode(line)
        sums, cnt = np.zeros((n_layer + 1, n_embd)), 0
        for s in range(0, len(ids), block_size):
            x = torch.tensor([ids[s:s + block_size]], device=device)
            model(x)
            for l in range(n_layer + 1):
                sums[l] += acts[l][0].sum(0).float().cpu().numpy()
            cnt += x.shape[1]
        out[:, li] = sums / cnt
    for h in hooks:
        h.remove()
    return out


# ------------------------------------------------------------ hand-made features
K = {c: i for i, c in enumerate('CcDdEFfGgAaB')}


def handcrafted(line):
    n = len(line)
    runs = [len(list(g)) for t, g in itertools.groupby(line) if t != 'R']
    notes = [K[c] for c in line if c != 'R']
    coll = [v for i, v in enumerate(notes) if i == 0 or v != notes[i - 1]]
    ints = [(b - a) % 12 for a, b in zip(coll, coll[1:])]
    ihist = np.bincount(ints, minlength=12) / max(len(ints), 1)
    rep = sum(a == b for a, b in zip(line, line[1:])) / max(n - 1, 1)
    return np.array([np.log(n), line.count('R') / n, rep, np.mean(runs) if runs else 0.0, *ihist])


# ------------------------------------------------------------ probes (grouped CV)
def cv_probe(X, y_dec, y_year, seed=0):
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.empty(len(y_dec), dtype=int)
    pred_year = np.empty(len(y_year))
    maj = np.empty(len(y_dec), dtype=int)
    mean_year = np.empty(len(y_year))
    for tr, te in skf.split(X, y_dec, piece_of):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        clf.fit(X[tr], y_dec[tr])
        pred[te] = clf.predict(X[te])
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
        reg.fit(X[tr], y_year[tr])
        pred_year[te] = reg.predict(X[te])
        vals, cnts = np.unique(y_dec[tr], return_counts=True)
        maj[te] = vals[np.argmax(cnts)]
        mean_year[te] = y_year[tr].mean()
    return dict(acc=(pred == y_dec).mean(), bal_acc=balanced_accuracy_score(y_dec, pred),
                acc_val_pieces=(pred == y_dec)[is_val_piece].mean(),
                mae=np.abs(pred_year - y_year).mean(),
                base_acc=(maj == y_dec).mean(), base_mae=np.abs(mean_year - y_year).mean())


rows = []


def record(source, layer, res):
    rows.append(dict(source=source, layer=layer, **{k: round(float(v), 4) for k, v in res.items()}))
    print(f'{source:12s} layer {str(layer):>4s}  acc {res["acc"]:.3f}  bal.acc {res["bal_acc"]:.3f}  '
          f'acc(val pieces) {res["acc_val_pieces"]:.3f}  year MAE {res["mae"]:.1f}  '
          f'[majority acc {res["base_acc"]:.3f}, mean-year MAE {res["base_mae"]:.1f}]')


print('\n--- extracting hidden states ---')
E_trained = embed(build(True))
E_random = embed(build(False))

print('\n--- probes (5-fold CV grouped by piece) ---')
for l in range(n_layer + 1):
    record('trained', str(l), cv_probe(E_trained[l], decade, year))
for l in range(n_layer + 1):
    record('untrained', str(l), cv_probe(E_random[l], decade, year))
H = np.stack([handcrafted(l) for l in lines])
record('handcrafted', '-', cv_probe(H, decade, year))

rng = np.random.default_rng(0)
shuf_res = []
for _ in range(args.shuffles):
    perm = rng.permutation(N)
    y_dec_s = decade[perm[piece_of]]
    y_year_s = year[perm[piece_of]]
    shuf_res.append(cv_probe(E_trained[n_layer], y_dec_s, y_year_s))
record('shuffled', str(n_layer), {k: np.mean([r[k] for r in shuf_res]) for k in shuf_res[0]})

with open(f'runs/{args.name}_task5_probes.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------ figures
layers = list(range(n_layer + 1))
acc = lambda src: [r['acc'] for r in rows if r['source'] == src and r['layer'] != '-']
plt.figure(figsize=(7, 4.5))
plt.plot(layers, acc('trained'), 'o-', label='trained model')
plt.plot(layers, acc('untrained'), 's--', label='untrained model (same architecture)')
hc = [r for r in rows if r['source'] == 'handcrafted'][0]['acc']
sh = [r for r in rows if r['source'] == 'shuffled'][0]['acc']
mj = [r for r in rows if r['source'] == 'trained'][0]['base_acc']
plt.axhline(hc, color='g', ls=':', label='hand-made features')
plt.axhline(mj, color='gray', ls=':', label='majority class')
plt.axhline(sh, color='r', ls=':', label='shuffled labels')
plt.xlabel('depth (0 = token embedding, k = after block k)')
plt.ylabel('decade accuracy (grouped 5-fold CV)')
plt.title('Linear probe: decade from mean hidden state')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'runs/{args.name}_task5_probe_by_layer.png', dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
dec_piece = decade[:N]
cmap = plt.get_cmap('viridis', len(np.unique(dec_piece)))
for ax, l in zip(axes, [0, n_layer // 2, n_layer]):
    Xp = E_trained[l].reshape(len(lines) // N, N, -1).mean(0)       # average the transposed copies
    Z = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(Xp))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=dec_piece, cmap=cmap, s=14)
    ax.set_title(f'PCA of piece embeddings, depth {l}')
plt.colorbar(sc, ax=axes, label='decade')
plt.savefig(f'runs/{args.name}_task5_pca.png', dpi=150, bbox_inches='tight')
print(f'\nsaved runs/{args.name}_task5_probes.csv, ..._probe_by_layer.png, ..._pca.png')