"""
Match every line of inputMelodies.txt to its source MIDI file by CONTENT,
independent of file order, tempo or the time grid.

Idea: take the sequence of notes (ignoring rests and durations), collapse
repeated pitch classes, and compare the sequence of intervals (mod 12) between
consecutive notes. The first ~12+ intervals of a melody identify it.

Usage (project folder, venv active):
    python match_files.py <folder-containing-BiMMuDa>
Writes piece_years.csv (one row per line of inputMelodies.txt).
Requires: numpy, mido
"""
import csv
import pathlib
import re
import sys
from collections import Counter

import mido
import numpy as np

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.')
files = sorted(root.rglob('*_full.mid'))
lines = [''.join(l.split()) for l in open('inputMelodies.txt', encoding='utf-8').read().splitlines()
         if l.strip()]
print(f'{len(files)} files, {len(lines)} lines')

P = 'CcDdEFfGgAaB'
K = {c: i for i, c in enumerate(P)}
MIN_LCP = 12          # shared leading intervals needed for a confident match


def intervals(pcs):
    seq = [p for i, p in enumerate(pcs) if i == 0 or p != pcs[i - 1]]   # collapse repeats
    return [(b - a) % 12 for a, b in zip(seq, seq[1:])]


def file_intervals(path):
    mid = mido.MidiFile(str(path))
    t, notes = 0, []
    for msg in mido.merge_tracks(mid.tracks):
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            notes.append((t, msg.note))
    notes.sort(key=lambda x: x[0])               # stable: keeps file order for ties
    return intervals([n % 12 for _, n in notes])


def line_intervals(line):
    return intervals([K[c] for c in line if c != 'R'])


def lcp(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


F = [file_intervals(f) for f in files]
L = [line_intervals(l) for l in lines]

rows, status, same_as_sorted, best_lcps = [], Counter(), 0, []
for p, li in enumerate(L):
    scores = np.array([lcp(li, fi) for fi in F])
    top = scores.max()
    winners = np.flatnonzero(scores == top)
    best_lcps.append(int(top))
    if top >= min(MIN_LCP, len(li)) and len(winners) == 1:
        j = int(winners[0])
        status['matched'] += 1
        same_as_sorted += (j == p)
        f = files[j]
        year = int(re.search(r'(19|20)\d\d', f.name).group())
        rows.append(dict(piece_id=p, file=f.name, year=year, decade=year // 10 * 10, lcp=int(top)))
    else:
        status['ambiguous' if top >= min(MIN_LCP, len(li)) else 'unmatched'] += 1
        rows.append(dict(piece_id=p, file='', year='', decade='', lcp=int(top)))

matched_files = Counter(r['file'] for r in rows if r['file'])
dups = {f: c for f, c in matched_files.items() if c > 1}

print(f'\nconfident matches: {status["matched"]}   ambiguous: {status["ambiguous"]}   '
      f'unmatched: {status["unmatched"]}')
print(f'of the matches, line index == sorted file index for {same_as_sorted} '
      f'({same_as_sorted / max(status["matched"], 1):.1%})')
print(f'best shared-prefix length: median {int(np.median(best_lcps))}, '
      f'10th percentile {int(np.percentile(best_lcps, 10))}')
print(f'files claimed by more than one line: {len(dups)} {list(dups)[:5]}')
bad = [r['piece_id'] for r in rows if not r['file']][:10]
print(f'first unresolved line indices: {bad}')

with open('piece_years.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['piece_id', 'file', 'year', 'decade', 'lcp'])
    w.writeheader()
    w.writerows(rows)
print('wrote piece_years.csv (blank year = unresolved)')
print('pieces per decade:', dict(sorted(Counter(r['decade'] for r in rows if r['decade'] != '').items())))