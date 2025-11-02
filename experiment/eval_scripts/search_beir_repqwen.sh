#!/bin/bash
MODEL_NAME_OR_PATH=brutusxu/RepQwen2.5-7B
TOKENIZER=Qwen/Qwen2.5-7B
SAVE_AS_ALIAS=repqwen
ENCODING_SAVE_DIR=temp
NUM_DEVICES=8  # Set this to the number of available GPUs
FAISS_INDEX_DIR=${WORKSPACE_DIR}/corpus

DATASETS=(
    arguana
    climate-fever
    dbpedia-entity
    fever
    fiqa
    hotpotqa
    nfcorpus
    nq
    quora
    scidocs
    scifact
    trec-covid
    webis-touche2020
)

for DATASET in "${DATASETS[@]}"
do
    SAVE_DIR=$FAISS_INDEX_DIR/beir_embedding_${SAVE_AS_ALIAS}_${DATASET}
    mkdir -p $SAVE_DIR

    # do search
    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.search \
    --query_reps ${SAVE_DIR}/queries_${DATASET}.pkl \
    --passage_reps "${SAVE_DIR}/corpus_${DATASET}*.pkl" \
    --depth 200 \
    --batch_size 64 \
    --save_text \
    --save_ranking_to $SAVE_DIR/rank.$DATASET.text 

done