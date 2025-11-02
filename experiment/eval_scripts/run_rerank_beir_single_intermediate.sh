#!/bin/bash

DATASET=$1

TOKENIZER=Qwen/Qwen2.5-7B
BASE_MODEL=Qwen/Qwen2.5-3B
SAVE_AS=rankqwen_3b_cl_rlhn

echo $SAVE_AS
echo $BASE_MODEL
echo $DATASET

CHECKPOINTS=(1000 2000 3000 4000 5068)
GPU_COUNT=8  # Explicitly set the number of GPUs available

for i in "${!CHECKPOINTS[@]}"
do

CHECKPOINT=${CHECKPOINTS[$i]}
GPU_ID=$((i % GPU_COUNT))

LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}/checkpoint-${CHECKPOINT}/
DATASET_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.json
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.${SAVE_AS}.checkpoint-${CHECKPOINT}.txt

CUDA_VISIBLE_DEVICES=$GPU_ID python -m tevatron.reranker.driver.rerank \
--output_dir=temp \
--model_name_or_path $BASE_MODEL \
--lora_name_or_path $LORA_NAME_OR_PATH \
--tokenizer_name $TOKENIZER \
--dataset_path $DATASET_PATH \
--per_device_eval_batch_size 8 \
--rerank_max_len 1024 \
--dataset_name json \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--append_eos_token \
--rerank_output_path $OUTPUT_PATH &
done
wait  # Wait for all rerank processes to finish


for CHECKPOINT in "${CHECKPOINTS[@]}"
do
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.${SAVE_AS}.checkpoint-${CHECKPOINT}.txt

echo "Evaluating checkpoint-${CHECKPOINT}..." >> eval_output/${DATASET}.${SAVE_AS}.intermediate.txt

python rankdistil_scripts/eval_scripts/beir_eval.py \
--ranklist $OUTPUT_PATH \
--dataset $DATASET >> eval_output/${DATASET}.${SAVE_AS}.intermediate.txt
done