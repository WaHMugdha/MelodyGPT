"""
One-at-a-time hyperparameter sweep around the baseline, several seeds each.

For every run it
  1. copies gpt.py with the hyperparameter lines at the top replaced
     (your gpt.py itself is never modified),
  2. trains it  -> runs/<name>_log.csv, runs/<name>_best.pt
  3. runs evaluate.py on the best checkpoint -> runs/<name>_eval.json
and finally writes runs/sweep_results.csv (one row per run) and
runs/sweep_summary.csv (mean/std per configuration + hyperparameter influence).

Finished runs are skipped, so you can stop and resume.

Usage:
    python sweep.py                         # everything, seeds 1,2,3
    python sweep.py --seeds 1               # quick first pass
    python sweep.py --groups dropout,layers # only some groups
    python sweep.py --summarise             # no training, just rebuild the tables
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--seeds', default='1,2,3')
p.add_argument('--groups', default='dropout,layers,embd,block,lr')
p.add_argument('--max_iters', type=int, default=3000)
p.add_argument('--gpt_file', default='gpt.py')
p.add_argument('--eval_iters', type=int, default=50,
               help='batches per loss estimate (gpt.py uses 200; 50 is plenty: the val set is small)')
p.add_argument('--tf32', action='store_true',
               help='faster fp32 matmuls on RTX 30xx/40xx and newer (no effect on older GPUs)')
p.add_argument('--only', default='', help='comma-separated config ids to train (e.g. final_rt_lr1e-3)')
p.add_argument('--mlflow', action='store_true', help='log every newly finished run to MLflow (see mlflow_log.py)')
p.add_argument('--summarise', action='store_true')
args = p.parse_args()

BASE = dict(batch_size=64, block_size=256, eval_interval=100, eval_iters=args.eval_iters,
            learning_rate=3e-4,
            n_embd=384, n_head=6, n_layer=6, dropout=0.2, max_iters=args.max_iters,
            use_alibi=False,   # needs the ALiBi version of gpt.py (it has a use_alibi line)
            n_copies=5, random_transpose=False)   # augmentation switches, also in that gpt.py

# group -> (hyperparameter, values tried besides the baseline value)
GROUPS = {
    'dropout': ('dropout', [0.1, 0.3, 0.4]),
    'layers': ('n_layer', [2, 4]),
    'embd': ('n_embd', [192, 288]),            # divisible by n_head = 6
    'block': ('block_size', [64, 128, 512]),   # if 512 runs out of GPU memory, see README note
    'lr': ('learning_rate', [1e-4, 1e-3]),
}

ALL_GROUPS = ['dropout', 'layers', 'embd', 'block', 'lr', 'alibi', 'aug', 'final']


def build_configs(group_names):
    cfgs = [dict(cid='base', key=None, value=None, hp=dict(BASE))]
    for g in group_names:                      # one-at-a-time hyperparameter groups
        if g in GROUPS:
            key, values = GROUPS[g]
            for v in values:
                hp = dict(BASE)
                hp[key] = v
                assert hp['n_embd'] % hp['n_head'] == 0, 'n_embd must be divisible by n_head'
                cfgs.append(dict(cid=f'{key}_{v:g}', key=key, value=v, hp=hp))
    if 'alibi' in group_names:                 # ALiBi vs absolute positions, same block sizes
        for b in (64, 128, 256):
            cfgs.append(dict(cid=f'alibi_bs{b}', key=None, value=None,
                             hp=dict(BASE, use_alibi=True, block_size=b)))
    if 'aug' in group_names:                   # augmentation ablation
        for cid, upd in (('aug_copies1', dict(n_copies=1)),
                         ('aug_copies3', dict(n_copies=3)),
                         ('aug_rt5', dict(random_transpose=True)),
                         ('aug_rt1', dict(n_copies=1, random_transpose=True))):
            cfgs.append(dict(cid=cid, key=None, value=None, hp=dict(BASE, **upd)))
    if 'final' in group_names:                 # candidate final configurations
        cfgs.append(dict(cid='final_rt_lr1e-3', key=None, value=None,
                         hp=dict(BASE, random_transpose=True, learning_rate=1e-3)))
        cfgs.append(dict(cid='final_rt_6k', key=None, value=None,
                         hp=dict(BASE, random_transpose=True, max_iters=6000)))
    return cfgs


seeds = [int(s) for s in args.seeds.split(',')]
configs = build_configs(args.groups.split(','))        # what gets TRAINED in this call
if args.only:                                          # --only cid1,cid2 : just these configurations
    configs = [c for c in configs if c['cid'] in args.only.split(',')]
all_configs = build_configs(ALL_GROUPS)                # what the summary tables always cover

os.makedirs('runs', exist_ok=True)


# ------------------------------------------------------------ running
def patch(src, values):
    for k, v in values.items():
        pat = re.compile(rf'^({k}\s*=\s*)([^#\n]*?)\s*(#.*)?$', re.M)
        assert len(pat.findall(src)) == 1, f'could not find a single "{k} = ..." line in gpt.py'
        src = pat.sub(lambda m: m.group(1) + repr(v) + ('  ' + m.group(3) if m.group(3) else ''),
                      src, count=1)
    return src


def done(name):
    return os.path.exists(f'runs/{name}_eval.json') and os.path.exists(f'runs/{name}_best.pt')


def run_one(cfg, seed):
    name = f"{cfg['cid']}_s{seed}"
    if done(name):
        print(f'[skip] {name}')
        return name
    hp = cfg['hp']
    src = open(args.gpt_file, encoding='utf-8').read()
    tmp = f'runs/_tmp_{name}.py'
    code = patch(src, dict(hp, run_name=name, seed=seed))
    if args.tf32:   # only in the temporary copy; gpt.py itself is untouched
        code = code.replace('torch.manual_seed(seed)',
                            "torch.manual_seed(seed)\ntorch.set_float32_matmul_precision('high')", 1)
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(code)
    t0 = time.time()
    print(f'[train] {name}  {hp}', flush=True)
    with open(f'runs/{name}_stdout.txt', 'w', encoding='utf-8') as out:
        r = subprocess.run([sys.executable, tmp], stdout=out, stderr=subprocess.STDOUT)
    os.remove(tmp)
    if r.returncode != 0:
        print(f'  !! training failed, see runs/{name}_stdout.txt (out of GPU memory?)')
        return None
    ev = [sys.executable, 'evaluate.py', '--name', name, '--gpt_file', args.gpt_file,
          '--block_size', str(hp['block_size']), '--n_embd', str(hp['n_embd']),
          '--n_head', str(hp['n_head']), '--n_layer', str(hp['n_layer']),
          '--dropout', str(hp['dropout']), '--n_midi', '0']
    if hp.get('use_alibi'):
        ev.append('--use_alibi')
    with open(f'runs/{name}_evalout.txt', 'w', encoding='utf-8') as out:
        r = subprocess.run(ev, stdout=out, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(f'  !! evaluation failed, see runs/{name}_evalout.txt')
        return None
    with open(f'runs/{name}_config.json', 'w') as f:
        json.dump(dict(hp, seed=seed, name=name), f, indent=2)
    print(f'  done in {time.time() - t0:.0f}s', flush=True)
    if args.mlflow:
        import mlflow_log
        mlflow_log.log_run(name)
    return name


# ------------------------------------------------------------ summarising
def run_row(cfg, seed):
    name = f"{cfg['cid']}_s{seed}"
    if not (os.path.exists(f'runs/{name}_eval.json') and os.path.exists(f'runs/{name}_log.csv')):
        return None            # checkpoints (.pt) are not needed to summarise results
    log = list(csv.DictReader(open(f'runs/{name}_log.csv')))
    vals = [float(r['val_loss']) for r in log]
    best_i = int(np.argmin(vals))
    ev = json.load(open(f'runs/{name}_eval.json'))
    tf, nov, js = ev['teacher_forced'], ev['novelty'], ev['js_divergence']
    st_r, st_g = ev['stats_real_val'], ev['stats_generated']
    return dict(
        name=name, config=cfg['cid'], seed=seed, **cfg['hp'],
        best_step=int(log[best_i]['step']), train_loss_at_best=float(log[best_i]['train_loss']),
        final_train_loss=float(log[-1]['train_loss']), final_val_loss=vals[-1],
        val_loss=tf['val_loss'], val_ppl=tf['val_ppl'], acc=tf['acc'], rest_acc=tf['rest_acc'],
        held_note_acc=tf['held_note_acc'], note_change_acc=tf['note_change_acc'],
        js_run=js['run_hist'], js_interval=js['interval_hist'], js_pitch=js['pitch_hist'],
        rest_ratio_gen=st_g['rest_ratio'], key_consistency_gen=st_g['key_consistency'],
        novelty_frac_in_train=nov['generated']['frac_in_train'],
        novelty_ref=nov['real_val']['frac_in_train'],
        self_rep_gen=nov['generated']['self_repetition'],
        self_rep_real=nov['real_val']['self_repetition'])


def summarise():
    rows = [r for c in all_configs for s in range(1, 6) if (r := run_row(c, s))]
    if not rows:
        print('no finished runs yet')
        return
    with open('runs/sweep_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    metrics = ['val_loss', 'val_ppl', 'rest_acc', 'note_change_acc', 'best_step',
               'novelty_frac_in_train', 'self_rep_gen']
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r['config']].append(r)
    summary = []
    for c in all_configs:
        rs = by_cfg.get(c['cid'])
        if not rs:
            continue
        rec = dict(config=c['cid'], key=c['key'] or '-', value=c['value'] if c['key'] else '-',
                   n_seeds=len(rs))
        for m in metrics:
            vals = np.array([r[m] for r in rs], dtype=float)
            rec[m + '_mean'] = vals.mean()
            rec[m + '_std'] = vals.std(ddof=1) if len(vals) > 1 else float('nan')
        summary.append(rec)
    with open('runs/sweep_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print('\n=== per configuration (mean +- std over seeds; val metrics from best checkpoint) ===')
    print(f'{"config":22s} {"n":>2s} {"val_loss":>16s} {"rest_acc":>14s} {"best_step":>10s} '
          f'{"novelty":>8s}')
    for s in summary:
        print(f'{s["config"]:22s} {s["n_seeds"]:2d} '
              f'{s["val_loss_mean"]:8.4f}+-{s["val_loss_std"]:.4f} '
              f'{s["rest_acc_mean"]:7.3f}+-{s["rest_acc_std"]:.3f} '
              f'{s["best_step_mean"]:10.0f} {s["novelty_frac_in_train_mean"]:8.3f}')

    # ALiBi vs absolute position embeddings at the same block size
    base_of = {256: 'base', 128: 'block_size_128', 64: 'block_size_64'}
    by_id = {s['config']: s for s in summary}
    pairs = [(s, by_id.get(base_of.get(int(s['config'].split('bs')[1])))) for s in summary
             if s['config'].startswith('alibi_bs')]
    if pairs:
        print('\n=== ALiBi vs absolute position embeddings (same block_size) ===')
        print(f'{"block_size":>10s} {"abs val_loss":>13s} {"alibi val_loss":>15s} {"delta":>8s} '
              f'{"abs rest_acc":>13s} {"alibi rest_acc":>15s}')
        for a, b in pairs:
            if b is None:
                continue
            bs = a['config'].split('bs')[1]
            print(f'{bs:>10s} {b["val_loss_mean"]:13.4f} {a["val_loss_mean"]:15.4f} '
                  f'{a["val_loss_mean"] - b["val_loss_mean"]:+8.4f} '
                  f'{b["rest_acc_mean"]:13.3f} {a["rest_acc_mean"]:15.3f}')
        print('  negative delta = ALiBi better. Compare deltas with the baseline seed noise below.')

    # data augmentation ablation vs the baseline (5 stored copies, no random transposition)
    aug = [s for s in summary if s['config'].startswith(('aug_', 'final_'))]
    b0 = by_id.get('base')
    if aug and b0:
        print('\n=== data augmentation ablation (same iterations, same validation pieces) ===')
        print(f'{"config":14s} {"val_loss":>9s} {"delta":>8s} {"rest_acc":>9s} {"best_step":>10s}')
        for s in [b0] + aug:
            print(f'{s["config"]:14s} {s["val_loss_mean"]:9.4f} '
                  f'{s["val_loss_mean"] - b0["val_loss_mean"]:+8.4f} {s["rest_acc_mean"]:9.3f} '
                  f'{s["best_step_mean"]:10.0f}')
        print('  copies1/3 = fewer stored transpositions; rt = random transposition on the fly.')

    # which hyperparameter matters most: spread of mean val loss over its tried values
    base = next((s for s in summary if s['config'] == 'base'), None)
    if base:
        print('\n=== influence of each hyperparameter on val_loss (max - min of config means) ===')
        infl = []
        for key in sorted({s['key'] for s in summary if s['key'] != '-'}):
            means = [base['val_loss_mean']] + [s['val_loss_mean'] for s in summary if s['key'] == key]
            infl.append((max(means) - min(means), key))
        noise = base['val_loss_std']
        for d, key in sorted(infl, reverse=True):
            print(f'  {key:14s} range {d:.4f}')
        print(f'  (seed-to-seed std of the baseline: {noise:.4f}; '
              f'ranges near or below this are not distinguishable from noise)')
    print('\nwrote runs/sweep_results.csv and runs/sweep_summary.csv')


# ------------------------------------------------------------ main
if not args.summarise:
    todo = len(configs) * len(seeds)
    print(f'{len(configs)} configurations x {len(seeds)} seeds = {todo} runs')
    t_all = time.time()
    failed = []
    for cfg in configs:
        for seed in seeds:
            if run_one(cfg, seed) is None:
                failed.append(f"{cfg['cid']}_s{seed}")
        summarise()           # refresh tables after every configuration
    print(f'\nall done in {(time.time() - t_all) / 60:.1f} min')
    if failed:
        print('failed runs:', failed)
else:
    summarise()