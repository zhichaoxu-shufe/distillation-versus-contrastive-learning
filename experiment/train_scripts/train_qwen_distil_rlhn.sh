#!/bin/bash
# by default HFTrainer uses linear scheduler

DATASET=brutusxu/rlhn-rerank-distil
OUTPUT_DIR=${WORKSPACE_DIR}/models/model_rankqwen_0.5b_distil_rlhn
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-0.5B
NUM_TRAIN_EPOCHS=1
LR=5e-5

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

deepspeed --module tevatron.distillation.train \
--deepspeed deepspeed/ds_zero2_config.json \
--output_dir $OUTPUT_DIR \
--model_name_or_path $MODEL_NAME_OR_PATH \
--lora \
--lora_target_modules q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj \
--bf16 \
--seed 43 \
--teacher_temp 1 \
--student_temp 1 \
--save_steps 1000 \
--dataset_name $DATASET \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--append_eos_token \
--rerank_max_len 256 \
--per_device_train_batch_size 4 \
--gradient_accumulation_steps 4 \
--gradient_checkpointing \
--train_group_size 32 \
--learning_rate $LR \
--logging_steps 1 \
--num_train_epochs $NUM_TRAIN_EPOCHS \
--warmup_steps 500 \
--overwrite_output_dir 