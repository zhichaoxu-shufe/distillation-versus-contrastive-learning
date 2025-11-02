#!/bin/bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-7B
SAVE_AS=${WORKSPACE_DIR}/models/repqwen_rlhn
ENCODING_SAVE_DIR=temp
NUM_DEVICES=8  # Set this to the number of available GPUs
OUTPUT_DIR=${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen_rlhn


mkdir -p $OUTPUT_DIR

for ((s=0; s<NUM_DEVICES; s++))
do
  (
    CUDA_VISIBLE_DEVICES=${s} python -m tevatron.retriever.driver.encode \
      --output_dir=$ENCODING_SAVE_DIR \
      --model_name_or_path $MODEL_NAME_OR_PATH \
      --lora_name_or_path $SAVE_AS \
      --lora \
      --bf16 \
      --per_device_eval_batch_size 16 \
      --normalize \
      --pooling eos \
      --append_eos_token \
      --passage_prefix "Passage: " \
      --append_eos_token \
      --attn_implementation "sdpa" \
      --passage_max_len 512 \
      --dataset_name Tevatron/msmarco-passage-corpus \
      --dataset_split train \
      --encode_output_path $OUTPUT_DIR/corpus.${s}.pkl \
      --dataset_number_of_shards 8 \
      --dataset_shard_index ${s}
  ) &
done

# Wait for all background processes to complete
wait

## Encode queries
for SPLIT in dl19 dl20 dev
do
    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode  \
    --output_dir=$ENCODING_SAVE_DIR \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --lora_name_or_path $SAVE_AS \
    --lora \
    --bf16 \
    --per_device_eval_batch_size 16 \
    --normalize \
    --pooling eos \
    --append_eos_token \
    --query_prefix "Query: " \
    --append_eos_token \
    --attn_implementation "sdpa" \
    --query_max_len 512 \
    --dataset_name Tevatron/msmarco-passage-aug \
    --dataset_split $SPLIT \
    --encode_output_path $OUTPUT_DIR/queries_$SPLIT.pkl \
    --encode_is_query
done

for SPLIT in dl19 dl20 dev
do
    # do search
    python -m tevatron.retriever.driver.search \
    --query_reps "$OUTPUT_DIR/queries_$SPLIT.pkl" \
    --passage_reps "$OUTPUT_DIR/corpus*.pkl" \
    --depth 1000 \
    --batch_size 64 \
    --save_text \
    --save_ranking_to $OUTPUT_DIR/rank.$SPLIT.text 
done
