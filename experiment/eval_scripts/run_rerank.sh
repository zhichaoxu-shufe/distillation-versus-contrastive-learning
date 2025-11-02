#!/bin/bash

TOKENIZER=Qwen/Qwen2.5-7B
BASE_MODEL=Qwen/Qwen2.5-7B
SAVE_AS=rankqwen_7b_distil

for SPLIT in dev dl19 dl20
do

LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}
DATASET_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}.jsonl
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}_${SAVE_AS}.text

CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
--output_dir=temp \
--model_name_or_path $BASE_MODEL \
--lora_name_or_path $LORA_NAME_OR_PATH \
--tokenizer_name Qwen/Qwen2.5-7B \
--dataset_path $DATASET_PATH \
--fp16 \
--per_device_eval_batch_size 16 \
--rerank_max_len 256 \
--dataset_name json \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--append_eos_token \
--rerank_output_path $OUTPUT_PATH

done