#!/bin/bash

DATASETS=(
    arguana
    fiqa
    nfcorpus
    scidocs
    scifact
    trec-covid
)

for DATASET in "${DATASETS[@]}"
do 
    python eval_scripts/beir_eval.py \
    --ranklist ./beir_embedding_$DATASET/rank.$DATASET.text \
    --dataset $DATASET
done