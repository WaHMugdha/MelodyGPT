# MelodyGPT

A character-level GPT repurposed to generate melodies (CS7CS4 final assignment, 2026/27).
The starting point is the week-9 GPT script. The model code is kept as in the original,
and every change is tagged `# [CHANGE]` in `gpt.py`.

## Dataset

`inputMelodiesAugmented.txt` holds 1825 melodies, one per line, derived from the
BiMMuDa MIDI collection:

- 365 original pieces, each present in 5 pitch-transposed versions (365 x 5 = 1825)
- 13 tokens: `C D E F G A B` (naturals), `c d f g a` (sharps: C#, D#, F#, G#, A#), and `R` (rest)
- each token is one time step; a held note is a repeated token
- about 708k tokens in total, median melody length 370 tokens (max 1218)

The training script also adds `\n` as an end-of-melody token, so the vocabulary has 14 entries.

## Repository layout

```
gpt.py                    GPT script (original code + minimal tagged changes)
explore_dataset.py        dataset exploration + piece-grouped train/val split
inputMelodiesAugmented.txt
inputMelodies.txt         simplified originals (before augmentation)
eda_output/              figures, summary.json, split_groups.json
runs/                     per-run logs, best checkpoints, samples
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy matplotlib mido
# install PyTorch with CUDA from https://pytorch.org (pick your CUDA version)
```

## Usage

1. Explore the data and create the split (writes `eda_output/`):

   ```powershell
   python explore_dataset.py
   ```

2. Train. Hyperparameters are variables at the top of `gpt.py`, as in the original:

   ```powershell
   python gpt.py
   ```

   Set `run_name` and `seed` at the top for each run. Outputs go to `runs/`:
   `<run_name>_log.csv` (train/val loss every 100 steps), `<run_name>_best.pt`
   (best-validation checkpoint) and `<run_name>_samples.txt` (generated melody).

## Train/validation split

All 5 transposed versions of a piece are kept on the same side of the split
(329 training pieces / 36 validation pieces). A random split by line, or taking the last
10% of the file, would put transposed copies of validation pieces into training and make
the validation loss look better than it is. `explore_dataset.py` finds the groups by
shifting each melody so its first note is `C`, which gives all transposed copies the same key.

## Changes from the original GPT script

| Area | Original | Now |
|---|---|---|
| Data | `inputMelodies.txt` as a raw character stream | augmented file, spaces removed, `\n` ends each melody |
| Split | first 90% / last 10% of the text | piece-grouped split from `split_groups.json` |
| Evaluation | every 500 steps | every 100 steps |
| Checkpointing | none | best-validation checkpoint and loss CSV |
| Generation | starts from token 0 | starts from `\n`, samples from the best checkpoint |
| Seed | hard-coded 1337 | `seed` variable |

Model classes, the loss and the optimiser are unchanged.

## Baseline result (unmodified architecture, seed 1337)

- 10.75M parameters, uniform-guess loss ln(14) = 2.64
- best validation loss 1.178 (perplexity about 3.25) at step 2200
- train loss falls to 0.50 while validation rises to 1.576 by step 5000, so the model
  overfits strongly. Hence the best checkpoint is kept.

## Status

- [x] Dataset exploration and leak-free split
- [x] Baseline training
- [ ] Evaluation of generated music (pitch/rest statistics, novelty, MIDI export)
- [ ] Architecture and hyperparameter experiments
- [ ] Analysis of what the model has learned (embeddings, probes, era comparison)

## Data acknowledgement

Melodies come from the BiMMuDa dataset; see the license and details inside the
`BiMMuDa` folder.