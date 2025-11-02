#!/bin/bash
# by default HFTrainer uses linear scheduler

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-7B
DATASET=rlhn/rlhn-680K
OUTPUT_DIR=${WORKSPACE_DIR}/models/repqwen_rlhn
LR=8e-5

deepspeed --module tevatron.retriever.driver.train \
  --deepspeed deepspeed/ds_zero3_config.json \
  --output_dir $OUTPUT_DIR \
  --model_name_or_path $MODEL_NAME_OR_PATH \
  --lora \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj \
  --save_steps 1000 \
  --dataset_name $DATASET \
  --query_prefix "Query: " \
  --passage_prefix "Passage: " \
  --bf16 \
  --attn_implementation flash_attention_2 \
  --pooling eos \
  --append_eos_token \
  --normalize \
  --temperature 0.01 \
  --per_device_train_batch_size 4 \
  --gradient_checkpointing \
  --train_group_size 16 \
  --learning_rate $LR \
  --query_max_len 32 \
  --passage_max_len 196 \
  --num_train_epochs 1 \
  --logging_steps 10 \
  --overwrite_output_dir \
  --warmup_steps 500 \
  --gradient_accumulation_steps 4