
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

TRAIN_DIR=/home/ubuntu/workplace/tevatron/examples/repllama
cd $TRAIN_DIR

deepspeed train.py \
--deepspeed ds_config.json \
--model_name_or_path meta-llama/Llama-3.1-8B \
--save_steps 200 \
--dataset_name Tevatron/msmarco-passage-aug \
--bf16 \
--per_device_train_batch_size 4 \
--gradient_accumulation_steps 4 \
--gradient_checkpointing \
--train_n_passages 16 \
--learning_rate 1e-4 \
--q_max_len 32 \
--p_max_len 196 \
--num_train_epochs 1 \
--logging_steps 10 \
--overwrite_output_dir \
--dataset_proc_num 9 \
--negatives_x_device \
--warmup_steps 100
