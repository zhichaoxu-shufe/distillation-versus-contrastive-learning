#!/bin/bash

MODEL_NAME_OR_PATH=${WORKSPACE_DIR}/rankdistil/model_rankllama3_depth200

for i in 0 1 2 3 4 5 6 7
do
    DATASET_PATH=./msmarco_passage_llama3/rerank_subsampled.train.split_${i}.jsonl
    OUTPUT_PATH=./msmarco_passage_llama3/rerank_subsampled.train.split_${i}.text
    CUDA_VISIBLE_DEVICES=$i python -m tevatron.reranker.driver.rerank \
    --output_dir=temp \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --tokenizer_name meta-llama/Llama-3.1-8B \
    --dataset_path $DATASET_PATH \
    --fp16 \
    --per_device_eval_batch_size 16 \
    --rerank_max_len 256 \
    --dataset_name json \
    --query_prefix "Query: " \
    --passage_prefix "Passage: " \
    --append_eos_token \
    --rerank_output_path $OUTPUT_PATH \
    & 
done
wait