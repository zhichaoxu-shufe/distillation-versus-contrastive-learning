#!/bin/bash

MODEL_NAME_OR_PATH=intfloat/e5-base-v2
TOKENIZER=intfloat/e5-base-v2
SAVE_AS_ALIAS=e5_base_v2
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
    scidocs
    scifact
    trec-covid
    webis-touche2020
)

for DATASET in "${DATASETS[@]}"
do
    SAVE_DIR=$FAISS_INDEX_DIR/beir_embedding_${SAVE_AS_ALIAS}_${DATASET}
    mkdir -p $SAVE_DIR

    for ((s=0; s<NUM_DEVICES; s++))
    do
    (
        CUDA_VISIBLE_DEVICES=${s} python -m tevatron.retriever.driver.encode \
        --output_dir=$ENCODING_SAVE_DIR \
        --tokenizer_name $TOKENIZER \
        --model_name_or_path $MODEL_NAME_OR_PATH \
        --fp16 \
        --per_device_eval_batch_size 32 \
        --normalize \
        --pooling average \
        --passage_prefix "passage: " \
        --attn_implementation "sdpa" \
        --passage_max_len 512 \
        --dataset_name Tevatron/beir-corpus \
        --dataset_config $DATASET \
        --dataset_split train \
        --encode_output_path $SAVE_DIR/corpus_$DATASET.${s}.pkl \
        --dataset_number_of_shards 8 \
        --dataset_shard_index ${s}
    ) &
    done

    # Wait for all background processes to complete
    wait

    ### Encode queries

    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode  \
    --output_dir=$ENCODING_SAVE_DIR \
    --tokenizer_name $TOKENIZER \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --fp16 \
    --per_device_eval_batch_size 32 \
    --normalize \
    --pooling average \
    --query_prefix "query: " \
    --attn_implementation "sdpa" \
    --query_max_len 512 \
    --dataset_name Tevatron/beir \
    --dataset_config $DATASET \
    --dataset_split test \
    --encode_output_path $SAVE_DIR/queries_$DATASET.pkl \
    --encode_is_query

    # do search
    CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.search \
    --query_reps ${SAVE_DIR}/queries_${DATASET}.pkl \
    --passage_reps "${SAVE_DIR}/corpus_${DATASET}*.pkl" \
    --depth 100 \
    --batch_size 64 \
    --save_text \
    --save_ranking_to $SAVE_DIR/rank.$DATASET.text 

    python rankdistil_scripts/eval_scripts/beir_eval.py \
    --ranklist $SAVE_DIR/rank.$DATASET.text \
    --dataset $DATASET > eval_output/$DATASET.$SAVE_AS_ALIAS.txt
done