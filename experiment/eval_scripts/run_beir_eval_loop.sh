#!/bin/bash

DATASETS=(
    arguana
    climate-fever
    dbpedia-entity
    fever
    fiqa
    hotpotqa
    nfcorpus
    nq
    scidocs
    scifact
    trec-covid
    webis-touche2020
)

SAVE_AS=rankqwen_0.5b_cl

for DATASET in "${DATASETS[@]}"
do 
    python rankdistil_scripts/eval_scripts/beir_eval.py \
    --ranklist ${WORKSPACE_DIR}/corpus/beir_embedding_repqwen_${DATASET}/rerank.${DATASET}.${SAVE_AS}.text \
    --dataset $DATASET > eval_output/${DATASET}.${SAVE_AS}.txt
done