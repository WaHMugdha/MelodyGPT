"""
Step 1: dataset exploration for the melody GPT assignment.

Run from the folder containing inputMelodiesAugmented.txt:
    python explore_dataset.py

Outputs go to ./eda_output/ (figures, summary.json, split_groups.json).
Requires: numpy, matplotlib  (pip install numpy matplotlib)
"""
import json
import os
import re
import random
from collections import Counter
from itertools import groupby

import numpy as np
import matplotlib.pyplot as plt

AUG_FILE = "inputMelodiesAugmented.txt"
ORIG_FILE = "inputMelodies.txt"   # optional, used to compare counts
OUT_DIR = "eda_output"
SEED = 1337

# Single-character tokens as written in the files: lowercase = sharp
# (c = C#, d = D#, f = F#, g = G#, a = A#), 'R' = rest.
PITCHES = ["C", "c", "D", "d", "E", "F", "f", "G", "g", "A", "a", "B"]
PITCH_TO_INT = {p: i for i, p in enumerate(PITCHES)}
INT_TO_PITCH = {i: p for p, i in PITCH_TO_INT.items()}

os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- loading
def tokenise(line):
    """All tokens are single characters, so ignore whitespace and split per char."""
    return [ch for ch in line if not ch.isspace()]


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    return [tokenise(l) for l in lines]


def transpose(melody, k):
    return [INT_TO_PITCH[(PITCH_TO_INT[t] + k) % 12] if t != "R" else "R" for t in melody]


def canonical(melody):
    """Transposition-invariant key: shift so the first non-rest note is C.
    All transposed copies of one piece map to the same key."""
    first = next((t for t in melody if t != "R"), None)
    if first is None:
        return tuple(melody)
    return tuple(transpose(melody, -PITCH_TO_INT[first]))


# ---------------------------------------------------------------- main
melodies = load(AUG_FILE)
n = len(melodies)
lengths = np.array([len(m) for m in melodies])
all_tokens = [t for m in melodies for t in m]
vocab = sorted(set(all_tokens))
counts = Counter(all_tokens)

print(f"Lines (melodies) in {AUG_FILE}: {n}")
print(f"Vocabulary ({len(vocab)}): {vocab}")
print(f"Total tokens: {len(all_tokens):,}")
print(f"Length  min/median/mean/max: {lengths.min()} / {int(np.median(lengths))} / "
      f"{lengths.mean():.0f} / {lengths.max()}")

if os.path.exists(ORIG_FILE):
    n_orig = len(load(ORIG_FILE))
    print(f"Lines in {ORIG_FILE}: {n_orig}  -> augmentation factor ~ {n / n_orig:.1f}x")

# ---------------------------------------------- group transposed copies
groups = {}
for idx, m in enumerate(melodies):
    groups.setdefault(canonical(m), []).append(idx)
group_list = list(groups.values())
sizes = Counter(len(g) for g in group_list)
print(f"\nDistinct underlying pieces (transposition-invariant): {len(group_list)}")
print(f"Copies per piece (size: how many pieces): {dict(sorted(sizes.items()))}")

# ---------------------------------------------- token stats
rest_ratio = counts["R"] / len(all_tokens)
print(f"\nRest proportion: {rest_ratio:.3%}")
print("Token frequencies:")
for t, c in counts.most_common():
    print(f"  {t:>3}: {c:>9,}  ({c / len(all_tokens):.2%})")

# pitch-class histogram on the ORIGINAL (one copy per piece) to avoid
# the uniform histogram that 12-fold transposition produces
one_copy = [melodies[g[0]] for g in group_list]
pc_counts = Counter(t for m in one_copy for t in m if t != "R")

# ---------------------------------------------- timing: run lengths
# If each token is a fixed time step, a held note shows up as repeats.
run_lengths = []
for m in one_copy:
    for tok, grp in groupby(m):
        run_lengths.append((tok, len(list(grp))))
note_runs = [l for t, l in run_lengths if t != "R"]
rest_runs = [l for t, l in run_lengths if t == "R"]
print(f"\nMean note run length: {np.mean(note_runs):.2f} tokens "
      f"(max {max(note_runs)})")
print(f"Mean rest run length: {np.mean(rest_runs):.2f} tokens "
      f"(max {max(rest_runs) if rest_runs else 0})")
frac_repeat = np.mean([m[i] == m[i + 1] for m in one_copy for i in range(len(m) - 1)])
print(f"P(next token == current token): {frac_repeat:.2%}")

# ---------------------------------------------- melodic intervals
intervals = []
for m in one_copy:
    notes = [PITCH_TO_INT[t] for t in m if t != "R"]
    # collapse repeats so we measure real note-to-note movement
    notes = [k for k, _ in groupby(notes)]
    for a, b in zip(notes, notes[1:]):
        d = (b - a) % 12
        intervals.append(d if d <= 6 else d - 12)
int_counts = Counter(intervals)

# ---------------------------------------------- duplicates / leakage check
unique_lines = len(set(tuple(m) for m in melodies))
print(f"\nExact duplicate lines: {n - unique_lines}")

# ---------------------------------------------- leak-free train/val split
random.seed(SEED)
shuffled = group_list[:]
random.shuffle(shuffled)
n_val = max(1, int(0.1 * len(shuffled)))
val_groups = shuffled[:n_val]
train_groups = shuffled[n_val:]
split = {
    "train_line_indices": sorted(i for g in train_groups for i in g),
    "val_line_indices": sorted(i for g in val_groups for i in g),
}
with open(os.path.join(OUT_DIR, "split_groups.json"), "w") as f:
    json.dump(split, f)
print(f"\nGrouped split: {len(train_groups)} train pieces "
      f"({len(split['train_line_indices'])} lines), "
      f"{len(val_groups)} val pieces ({len(split['val_line_indices'])} lines)")
print("Saved split_groups.json (use these line indices, don't split randomly by line).")

# ---------------------------------------------- summary json
summary = {
    "n_lines": n,
    "n_distinct_pieces": len(group_list),
    "vocab": vocab,
    "total_tokens": len(all_tokens),
    "length_min": int(lengths.min()),
    "length_median": float(np.median(lengths)),
    "length_mean": float(lengths.mean()),
    "length_max": int(lengths.max()),
    "rest_ratio": rest_ratio,
    "mean_note_run": float(np.mean(note_runs)),
    "p_repeat_next": float(frac_repeat),
}
with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------- figures
fig, ax = plt.subplots(2, 3, figsize=(16, 9))

ax[0, 0].hist(lengths, bins=40)
ax[0, 0].set(title="Melody length (tokens)", xlabel="tokens", ylabel="count")

order = [t for t, _ in counts.most_common()]
ax[0, 1].bar(order, [counts[t] for t in order])
ax[0, 1].set(title="Token frequency (augmented set)")

ax[0, 2].bar(PITCHES, [pc_counts[p] for p in PITCHES])
ax[0, 2].set(title="Pitch-class histogram (one copy per piece)")

ax[1, 0].hist(note_runs, bins=range(1, min(max(note_runs), 40) + 2))
ax[1, 0].set(title="Note run length (repeated tokens = held note)",
             xlabel="tokens", yscale="log")

ks = sorted(int_counts)
ax[1, 1].bar(ks, [int_counts[k] for k in ks])
ax[1, 1].set(title="Melodic intervals (semitones, repeats collapsed)")

ax[1, 2].bar(list(sorted(sizes)), [sizes[s] for s in sorted(sizes)])
ax[1, 2].set(title="Transposed copies per underlying piece",
             xlabel="copies", ylabel="pieces")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_overview.png"), dpi=150)
print(f"\nSaved figures and summary to ./{OUT_DIR}/")