"""
Log finished runs to MLflow WITHOUT touching gpt.py: everything is read from the files that
gpt.py / sweep.py / evaluate.py already write into runs/.

Per run it logs
  params     : hyperparameters (from runs/<name>_config.json, written by sweep.py)
  curves     : train_loss and val_loss at every evaluation step
  metrics    : best validation loss/step, evaluate.py results (loss, perplexity, accuracies,
               rest / held-note / note-change accuracy, JS divergences, novelty, n-gram baselines)
  artifacts  : config, eval json, samples, generated melodies, prompt examples, stdout, loss log,
               Task-5 files (runs/<name>_task5_*), optionally the best checkpoint
  tags       : config id, group (baseline / augmentation / alibi / final-candidate / hp:<name>), seed

Usage (project folder, venv active):
    python -m pip install mlflow
    python mlflow_log.py --all                     # backfill every finished run (skips logged ones)
    python mlflow_log.py --names base_s1 final_rt_lr1e-3_s1
    python mlflow_log.py --all --with_models       # also store each best checkpoint (~43 MB)
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # then open http://127.0.0.1:5000
"""
import argparse
import csv
import glob
import json
import os
import re

import mlflow

TRACKING_URI = 'sqlite:///mlflow.db'
EXPERIMENT = 'MelodyGPT'


def group_of(cid):
    if cid == 'base':
        return 'baseline'
    for prefix, group in (('aug_', 'augmentation'), ('alibi_', 'alibi'), ('final_', 'final-candidate')):
        if cid.startswith(prefix):
            return group
    for k in ('dropout', 'n_layer', 'n_embd', 'block_size', 'learning_rate'):
        if cid.startswith(k + '_'):
            return 'hp:' + k
    return 'other'


def already_logged(name):
    df = mlflow.search_runs(experiment_names=[EXPERIMENT], max_results=1,
                            filter_string=f"tags.run_name = '{name}'")
    return len(df) > 0


def log_run(name, with_models=False, force=False):
    path = lambda suffix: f'runs/{name}_{suffix}'
    if not os.path.exists(path('log.csv')):
        print(f'[skip] {name}: no loss log')
        return
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    if already_logged(name) and not force:
        print(f'[skip] {name}: already in MLflow')
        return

    cid = re.sub(r'_s\d+$', '', name)
    seed = re.search(r'_s(\d+)$', name)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({'run_name': name, 'config': cid, 'group': group_of(cid),
                         'seed': seed.group(1) if seed else '-'})

        if os.path.exists(path('config.json')):
            cfg = json.load(open(path('config.json')))
            mlflow.log_params({k: v for k, v in cfg.items() if k != 'name'})

        rows = list(csv.DictReader(open(path('log.csv'))))
        for r in rows:
            mlflow.log_metrics({'train_loss': float(r['train_loss']),
                                'val_loss': float(r['val_loss'])}, step=int(r['step']))
        best = min(rows, key=lambda r: float(r['val_loss']))
        mlflow.log_metrics({'best_val_loss_during_training': float(best['val_loss']),
                            'best_step': int(best['step'])})

        if os.path.exists(path('eval.json')):
            ev = json.load(open(path('eval.json')))
            mlflow.log_metrics({f'eval_{k}': v for k, v in ev['teacher_forced'].items()})
            mlflow.log_metrics({f'js_{k}': v for k, v in ev['js_divergence'].items()})
            nov, gen = ev['novelty'], ev['stats_generated']
            mlflow.log_metrics({
                'novelty_generated': nov['generated']['frac_in_train'],
                'novelty_real_reference': nov['real_val']['frac_in_train'],
                'self_repetition_generated': nov['generated']['self_repetition'],
                'self_repetition_real': nov['real_val']['self_repetition'],
                'gen_rest_ratio': gen['rest_ratio'], 'gen_p_repeat': gen['p_repeat'],
                'gen_mean_note_run': gen['mean_note_run'],
                'gen_key_consistency': gen['key_consistency']})
            for k, v in ev.get('ngram_baselines', {}).items():
                mlflow.log_metric(f'baseline_{k}', v)

        for suffix in ('config.json', 'eval.json', 'samples.txt', 'generated.txt', 'prompts.txt',
                       'stdout.txt', 'log.csv'):
            if os.path.exists(path(suffix)):
                mlflow.log_artifact(path(suffix))
        for f in glob.glob(f'runs/{name}_task5_*'):
            mlflow.log_artifact(f, artifact_path='task5')
        if with_models and os.path.exists(path('best.pt')):
            mlflow.log_artifact(path('best.pt'), artifact_path='model')
    print(f'[logged] {name}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--all', action='store_true')
    p.add_argument('--names', nargs='*', default=[])
    p.add_argument('--with_models', action='store_true')
    p.add_argument('--force', action='store_true', help='log again even if already in MLflow')
    a = p.parse_args()
    names = list(a.names)
    if a.all:
        names += sorted({os.path.basename(f)[:-len('_log.csv')] for f in glob.glob('runs/*_log.csv')})
    for n in names:
        log_run(n, with_models=a.with_models, force=a.force)
    print('\nview with:  mlflow ui --backend-store-uri sqlite:///mlflow.db')