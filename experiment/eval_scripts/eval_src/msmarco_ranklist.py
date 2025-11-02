import os
import sys
import argparse
import numpy as np
import json
from collections import defaultdict
import pytrec_eval

def read_ranklist(fname):
    res = defaultdict(dict)
    fin = open(fname, "r")
    for line in fin:
        qid, pid, score, rank = line.strip().split("\t")
        res[qid][pid] = 1000.0 - int(rank)
    return res

parser = argparse.ArgumentParser()
parser.add_argument("--ranklist", type=str, required=True)

args = parser.parse_args()

print(f"Evaluating ranklist -> {args.ranklist}")

res = defaultdict(list)
with open(args.ranklist, "r") as fin:
    for line in fin:
        qid, pid, score, rank = line.strip().split("\t")
        res[qid].append(pid)

fin.close()

with open(args.ranklist, "w") as fout:
    for qid, ranklist in res.items():
        for i, pid in enumerate(ranklist):
            fout.write(f"{qid}\t{pid}\t{i+1}\n")
fout.close()
