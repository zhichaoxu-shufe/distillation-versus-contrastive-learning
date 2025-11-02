#!/bin/bash

TOKENIZER=google/recurrentgemma-2b
BASE_MODEL=google/recurrentgemma-2b
MODEL_TYPE=recurrent_gemma
SAVE_AS=rankgemma_2b_distil

echo $SAVE_AS
echo $BASE_MODEL

DATASETS=(
    arguana
    fiqa
    nfcorpus
    scidocs
    scifact
    trec-covid
    webis-touche2020
    quora
    climate-fever
    dbpedia-entity
    fever
    hotpotqa
    nq
)

for DATASET in "${DATASETS[@]}"
do
LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}
DATASET_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_repqwen_${DATASET}/rerank.${DATASET}.json
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_repqwen_${DATASET}/rerank.${DATASET}.${SAVE_AS}.text

CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
--output_dir=temp \
--model_name_or_path $BASE_MODEL \
--model_type $MODEL_TYPE \
--lora_name_or_path $LORA_NAME_OR_PATH \
--tokenizer_name $TOKENIZER \
--dataset_path $DATASET_PATH \
--fp16 \
--per_device_eval_batch_size 8 \
--rerank_max_len 1024 \
--dataset_name json \
--query_prefix "Query: " \
--passage_prefix "Passage: " \
--append_eos_token \
--rerank_output_path $OUTPUT_PATH

python rankdistil_scripts/eval_scripts/beir_eval.py \
--ranklist ${WORKSPACE_DIR}/corpus/beir_embedding_repqwen_${DATASET}/rerank.${DATASET}.${SAVE_AS}.text \
--dataset $DATASET > eval_output/${DATASET}.${SAVE_AS}.text
done

