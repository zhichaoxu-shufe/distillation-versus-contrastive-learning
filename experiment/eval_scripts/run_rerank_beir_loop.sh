#!/bin/bash

TOKENIZER=Qwen/Qwen2.5-0.5B
BASE_MODEL=Qwen/Qwen2.5-0.5B
SAVE_AS=rankqwen_0.5b_distil_rlhn

echo $SAVE_AS
echo $BASE_MODEL

# DATASETS=(
#     arguana
#     climate-fever
#     dbpedia-entity
#     fever
#     fiqa
#     hotpotqa
#     nfcorpus
#     nq
#     scidocs
#     scifact
#     trec-covid
#     webis-touche2020
#     quora
# )

DATASETS=(
    arguana
    fiqa
    nfcorpus
    scidocs
    scifact
    trec-covid
    webis-touche2020
)

for DATASET in "${DATASETS[@]}"
do
LORA_NAME_OR_PATH=${WORKSPACE_DIR}/models/model_${SAVE_AS}
DATASET_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.json
OUTPUT_PATH=${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.${SAVE_AS}.text

CUDA_VISIBLE_DEVICES=0 python -m tevatron.reranker.driver.rerank \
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
--rerank_output_path $OUTPUT_PATH

python rankdistil_scripts/eval_scripts/beir_eval.py \
--ranklist ${WORKSPACE_DIR}/corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.${SAVE_AS}.text \
--dataset $DATASET > eval_output/${DATASET}.${SAVE_AS}.text
done