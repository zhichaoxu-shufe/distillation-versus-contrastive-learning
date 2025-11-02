#!/bin/bash

shard_index=$1

python rankdistil/process_rerank_distil_dataset_rlhn.py \
--dataset_name rlhn/rlhn-680K \
--dataset_split train \
--dataset_number_of_shards 64 \
--batch_size 1 \
--rerank_max_len 512 \
--dataset_shard_index $shard_index \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--append_eos_token \
--model_name_or_path Qwen/Qwen2.5-7B \
--tokenizer_name Qwen/Qwen2.5-7B \
--lora_name_or_path checkpoints/model_rankqwen_7b_cl_rlhn \
--fp16 \
--output_dir corpus/rlhn_distillation