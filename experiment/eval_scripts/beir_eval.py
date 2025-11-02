import os
import sys
import argparse
import numpy as np
import json
from collections import defaultdict
import pytrec_eval
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.datasets.data_loader import GenericDataLoader
from beir import util

def read_ranklist(fname):
    res = defaultdict(dict)
    fin = open(fname, "r")
    for line in fin:
        qid, _, pid, rank, score, dummy = line.strip().split(" ")
        res[qid][pid] = float(score)
    return res


parser = argparse.ArgumentParser()

parser.add_argument("--ranklist", type=str, required=True)
parser.add_argument("--dataset", type=str, required=True)

args = parser.parse_args()

print(f"Evaluating ranklist -> {args.ranklist}")
print(f"Evaluating dataset -> {args.dataset}")

url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{args.dataset}.zip"
out_dir = "./beir_cache"
data_path = util.download_and_unzip(url, out_dir)

if args.dataset == "msmarco":
    split = "dev"
else:
    split = "test"

corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

ranklists = read_ranklist(args.ranklist)

evaluator = EvaluateRetrieval()

ndcg, map, recall, precision = evaluator.evaluate(qrels=qrels, results=ranklists, k_values=[10, 100, 1000])

print(ndcg)
print(map)
print(recall)
print(precision)
