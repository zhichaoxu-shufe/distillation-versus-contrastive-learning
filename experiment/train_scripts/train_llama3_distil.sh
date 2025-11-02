#!/bin/bash
# by default HFTrainer uses linear scheduler

DATASET=brutusxu/msmarco-passage-rerank-distil
OUTPUT_DIR=${WORKSPACE_DIR}/rankdistil/model_rankllama3_distil
MODEL_NAME_OR_PATH=meta-llama/Llama-3.1-8B

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

deepspeed --module tevatron.distillation.train \
--deepspeed deepspeed/ds_zero2_config.json \
--output_dir $OUTPUT_DIR \
--model_name_or_path $MODEL_NAME_OR_PATH \
--lora \
--lora_target_modules q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj \
--save_steps 200 \
--dataset_name $DATASET \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--bf16 \
--append_eos_token \
--rerank_max_len 256 \
--per_device_train_batch_size 4 \
--gradient_accumulation_steps 4 \
--gradient_checkpointing \
--train_group_size 32 \
--learning_rate 1e-4 \
--logging_steps 1 \
--num_train_epochs 1 \
--warmup_steps 500 \
--overwrite_output_dir 