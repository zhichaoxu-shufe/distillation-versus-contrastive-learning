#!/bin/bash

DATASET=Tevatron/msmarco-passage-aug
CORPUS=Tevatron/msmarco-passage-corpus
SPLIT=dev
RETRIEVAL_RESULTS=${WORKSPACE_DIR}/corpus/msmarco_passage_e5_base_v2/rank.dev.text
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_e5_base_v2/rerank.dev.jsonl
DEPTH=200

python -m examples.reranker.prepare_rerank_file \
--query_data_name $DATASET \
--query_data_split $SPLIT \
--corpus_data_name $CORPUS \
--retrieval_results $RETRIEVAL_RESULTS \
--output_path $OUTPUT_PATH \
--depth $DEPTH