#!bin/bash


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

for DATASET in "${DATASETS[@]}"
do
    python examples/rankllama/prepare_rerank_file.py \
    --query_data_name Tevatron/beir \
    --query_data_split test \
    --corpus_data_name Tevatron/beir-corpus \
    --dataset_config $DATASET \
    --retrieval_results corpus/beir_embedding_e5_base_v2_${DATASET}/rank.${DATASET}.text \
    --output_path corpus/beir_embedding_e5_base_v2_${DATASET}/rerank.${DATASET}.json \
    --depth 200 
done