import os
import sys
import gzip
import json
import copy
import random
from tqdm import tqdm
from collections import defaultdict
import argparse

from datasets import load_dataset, Dataset, DatasetDict
import ir_datasets

parser = argparse.ArgumentParser()
parser.add_argument("--ranklist", type=str, required=True)
parser.add_argument("--num_negatives", type=int, default=31)
parser.add_argument("--depth", type=int, default=200)
args = parser.parse_args()

# load ranklist
ranklists = defaultdict(set)
with open(args.ranklist, "r") as fin:
    for line in fin:
        qid, pid, rank = line.strip().split("\t")
        if int(rank) <= args.depth:
            ranklists[qid].add(pid)
fin.close()

dataset = ir_datasets.load("msmarco-passage/train")

queries_dict = {}
for query in tqdm(dataset.queries_iter(), desc="loading queries"):
    queries_dict[query.query_id] = query.text

# load train qrels dict
qrels_dict = defaultdict(list)
for qrel in tqdm(dataset.qrels_iter()):
    if qrel.relevance > 0:
        qrels_dict[qrel.query_id].append(qrel.doc_id) 
del dataset

dataset = []
for qid, ranklist in tqdm(ranklists.items(), desc="gathering negative pids"):
    new_entry = {
        "query_id": "",
        "query": "",
        "positive_pids": [],
        "negative_pids": []
    }
    new_entry["query_id"] = qid
    new_entry["positive_pids"] = qrels_dict[qid]
    negative_pids = copy.deepcopy(ranklists[qid])

    # remove positive pid
    for positive_pid in qrels_dict[qid]:
        if positive_pid in negative_pids:
            negative_pids.remove(positive_pid)

    new_entry["negative_pids"] = list(random.sample(list(negative_pids), args.num_negatives))
    dataset.append(new_entry)

print(f"total number of entries -> {len(dataset)}")

# load msmarco corpus
msmarco_corpus = load_dataset("Tevatron/msmarco-passage-corpus", split="train")

msmarco_corpus_dict = {}
for entry in tqdm(msmarco_corpus, desc="loading corpus"):
    if entry["title"] not in  ["-", ""]:
        msmarco_corpus_dict[entry["docid"]] = {"title": entry["title"], "text": entry["text"]}
    else:
        msmarco_corpus_dict[entry["docid"]] = {"text": entry["text"]}

res = []
for i, entry in tqdm(enumerate(dataset), desc="constructing training pairs"):
    new_entry = {
        "query_id": "",
        "query": "",
        "positive_passages": [],
        "negative_passages": []
    }
    new_entry["query_id"] = entry["query_id"]
    new_entry["query"] = queries_dict[entry["query_id"]]
    new_entry["positive_passages"] = [msmarco_corpus_dict[i] for i in entry["positive_pids"]]
    new_entry["negative_passages"] = [msmarco_corpus_dict[i] for i in entry["negative_pids"]]
    res.append(new_entry)

# sanity check
print(res[0])
del dataset

new_dataset = Dataset.from_list(res)
new_dataset = DatasetDict({"train": new_dataset})
hf_token = ""
new_dataset.push_to_hub("", private=True, token=hf_token)
