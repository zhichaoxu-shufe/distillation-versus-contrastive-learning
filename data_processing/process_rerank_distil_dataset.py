import os
import sys
import json
from tqdm import tqdm
from collections import defaultdict
import argparse

from datasets import load_dataset, Dataset, DatasetDict

import ir_datasets

def read_ranklist(ranklist_file):
    res = defaultdict(list)
    with open(ranklist_file, "r") as fin:
        for line in fin:
            qid, pid, score = line.strip().split("\t")
            res[qid].append([pid, float(score)])
    return res

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", type=str)
parser.add_argument("--ranklist", type=str)
parser.add_argument("--num_splits", type=int)

args = parser.parse_args()

ranklist = {}
for i in range(args.num_splits):
    ranklist_file = os.path.join(args.input_dir, f"rerank_subsampled.train.split_{i}.text")
    ranklist_ = read_ranklist(ranklist_file)
    for k, v in ranklist_.items():
        if k not in ranklist:
            ranklist[k] = []
        ranklist[k].extend(v)

with open(os.path.join(args.input_dir, "rerank_subsampled.train.text"), "w") as fout:
    for k, v in ranklist.items():
        for line in v:
            fout.write(f"{k}\t{line[0]}\t{line[1]}\n")
fout.close()
sys.exit()

dataset = ir_datasets.load("msmarco-passage/train")

queries_dict = {}
for query in tqdm(dataset.queries_iter(), desc="loading queries"):
    queries_dict[query.query_id] = query.text

# load msmarco corpus
msmarco_corpus = load_dataset("Tevatron/msmarco-passage-corpus", split="train")

msmarco_corpus_dict = {}
for entry in tqdm(msmarco_corpus, desc="loading corpus"):
    if entry["title"] not in  ["-", ""]:
        msmarco_corpus_dict[entry["docid"]] = {"title": entry["title"], "text": entry["text"]}
    else:
        msmarco_corpus_dict[entry["docid"]] = {"text": entry["text"]}

res = []
for k, v in tqdm(ranklist.items(), desc="constructing training pairs"):
    print(len(v))
    new_entry = {
        "query_id": "",
        "query": "",
        "passages": [],
        "scores": []
    }
    new_entry["query_id"] = k
    new_entry["query"] = queries_dict[k]
    new_entry["passages"] = [msmarco_corpus_dict[line[0]] for line in v]
    new_entry["scores"] = [line[1] for line in v]
    res.append(new_entry)

# sanity check
print(res[0])
del dataset

new_dataset = Dataset.from_list(res)
new_dataset = DatasetDict({"train": new_dataset})
hf_token = ""
new_dataset.push_to_hub("", private=True, token=hf_token)