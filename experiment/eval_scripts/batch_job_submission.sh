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
    quora
)

# Loop through datasets and submit jobs
for DATASET in "${DATASETS[@]}"; do
    sbatch --ntasks 1 \
    --job-name rerank-job \
    -p ml-p4d-24xlarge-us-west-2d \
    --wrap "bash rankdistil_scripts/eval_scripts/run_rerank_beir_single_intermediate.sh ${DATASET}"
done