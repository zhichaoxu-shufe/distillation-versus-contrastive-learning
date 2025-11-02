#!/bin/bash

INPUT_DIR=msmarco_passage_qwen2.5

python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 dl19-passage \
$INPUT_DIR/rank.dl19.text 

python -m pyserini.eval.trec_eval -c -m recall.100 dl19-passage \
$INPUT_DIR/rank.dl19.text 

python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 dl20-passage \
$INPUT_DIR/rank.dl20.text 

python -m pyserini.eval.trec_eval -c -m recall.100 dl20-passage \
$INPUT_DIR/rank.dl20.text 

# ~/.cache/pyserini/topics-and-qrels/qrels.msmarco-passage.dev-subset.txt
python -m pyserini.eval.trec_eval -c -M 10 -m recip_rank msmarco-passage-dev-subset \
$INPUT_DIR/rank.dev.text

python -m pyserini.eval.trec_eval -c -m recall.1000 msmarco-passage-dev-subset \
$INPUT_DIR/rank.dev.text