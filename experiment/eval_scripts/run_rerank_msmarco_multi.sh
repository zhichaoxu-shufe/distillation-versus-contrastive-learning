#!/bin/bash

TOKENIZER=Qwen/Qwen2.5-7B

for SPLIT in dl19 dl20 dev 

do
    DATASET_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}.jsonl
    
    BASE_MODEL=Qwen/Qwen2.5-0.5B
    SAVE_AS=rankqwen_0.5b_cl
    
    LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}/
    OUTPUT_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}.${SAVE_AS}.text

    CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
    --output_dir=temp \
    --model_name_or_path $BASE_MODEL \
    --lora_name_or_path $LORA_NAME_OR_PATH \
    --tokenizer_name $TOKENIZER \
    --dataset_path $DATASET_PATH \
    --fp16 \
    --per_device_eval_batch_size 16 \
    --rerank_max_len 256 \
    --dataset_name json \
    --query_prefix "Query: " \
    --passage_prefix "Passage: " \
    --append_eos_token \
    --rerank_output_path $OUTPUT_PATH

    # BASE_MODEL=Qwen/Qwen2.5-1.5B
    # SAVE_AS=rankqwen_1.5b_cl
    
    # LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}
    # OUTPUT_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}.${SAVE_AS}.text

    # CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
    # --output_dir=temp \
    # --model_name_or_path $BASE_MODEL \
    # --lora_name_or_path $LORA_NAME_OR_PATH \
    # --tokenizer_name $TOKENIZER \
    # --dataset_path $DATASET_PATH \
    # --fp16 \
    # --per_device_eval_batch_size 16 \
    # --rerank_max_len 256 \
    # --dataset_name json \
    # --query_prefix "Query: " \
    # --passage_prefix "Passage: " \
    # --append_eos_token \
    # --rerank_output_path $OUTPUT_PATH

    # BASE_MODEL=Qwen/Qwen2.5-3B
    # SAVE_AS=rankqwen_3b_cl
    
    # LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}
    # OUTPUT_PATH=${WORKSPACE_DIR}/corpus/msmarco_passage_qwen/rerank.${SPLIT}.${SAVE_AS}.text

    # CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
    # --output_dir=temp \
    # --model_name_or_path $BASE_MODEL \
    # --lora_name_or_path $LORA_NAME_OR_PATH \
    # --tokenizer_name $TOKENIZER \
    # --dataset_path $DATASET_PATH \
    # --fp16 \
    # --per_device_eval_batch_size 16 \
    # --rerank_max_len 256 \
    # --dataset_name json \
    # --query_prefix "Query: " \
    # --passage_prefix "Passage: " \
    # --append_eos_token \
    # --rerank_output_path $OUTPUT_PATH

done