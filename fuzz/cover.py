#!/usr/bin/env python3
"""Prints the corpus files to keep from a libFuzzer merge control file (-merge_control_file):
a greedy weighted set cover of its edges (COV lines), each step the file with the most new
edges per byte, within a byte budget. A plain -merge=1 keeps files for features, not edges,
which held 113 KB for fuzz_photon_map alone.

Usage: cover.py CONTROL_FILE BUDGET_BYTES
"""
import os
import sys

ctl, budget = sys.argv[1], int(sys.argv[2])
lines = open(ctl).read().split('\n')
n = int(lines[0])
files = lines[2:2 + n]
cov = {}
for line in lines[2 + n:]:
    t = line.split()
    if t and t[0] == 'COV':
        cov[int(t[1])] = set(map(int, t[2:]))
size = {i: max(os.path.getsize(files[i]), 1) for i in cov}
want = set().union(*cov.values())
got, pick, total = set(), [], 0
while got != want:
    i = max(cov, key=lambda i: (len(cov[i] - got) / size[i], -size[i]))
    if not cov[i] - got or total + size[i] > budget:
        break
    got |= cov[i]
    pick.append(files[i])
    total += size[i]
print(f'# {len(pick)} files, {total} B, {len(got)}/{len(want)} edges', file=sys.stderr)
print('\n'.join(pick))
