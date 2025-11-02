import os
import sys
import time
import logging
from contextlib import nullcontext

import numpy as np
from tqdm import tqdm
import json

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer
from transformers import HfArgumentParser

from tevatron.retriever.arguments import ModelArguments, DataArguments, \
    TevatronSpladeTrainingArguments as TrainingArguments
from tevatron.retriever.dataset import EncodeDataset
from tevatron.retriever.collator import EncodeCollator
from tevatron.retriever.modeling import EncoderOutput, SpladeModelForCLM

logger = logging.getLogger(__name__)

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    if training_args.local_rank > 0 or training_args.n_gpu > 1:
        raise NotImplementedError('Multi-GPU encoding is not supported.')

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'right'

    if training_args.bf16:
        torch_dtype = torch.bfloat16
    elif training_args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    
    # TODO: investigate the problem in model loading with config specified
    model = SpladeModelForCLM.load(
        model_name_or_path=model_args.model_name_or_path,
        pooling=model_args.pooling,
        normalize=model_args.normalize,
        lora_name_or_path=model_args.lora_name_or_path,
        cache_dir=model_args.cache_dir,
        torch_dtype=torch_dtype,
        attn_implementation=model_args.attn_implementation,
        trust_remote_code=True,
    )

    encode_dataset = EncodeDataset(
        data_args=data_args,
    )

    encode_collator = EncodeCollator(
        data_args=data_args,
        tokenizer=tokenizer,
    )

    encode_loader = DataLoader(
        encode_dataset,
        batch_size=training_args.per_device_eval_batch_size,
        collate_fn=encode_collator,
        shuffle=False,
        drop_last=False,
        num_workers=training_args.dataloader_num_workers,
    )

    lookup_indices = []
    model = model.to(training_args.device)
    if (training_args.bf16 or training_args.fp16):
        model = model.to(torch.float16) 
    # model = torch.compile(model)
    model.eval()
    vocab_dict = tokenizer.get_vocab()
    vocab_dict = {v: k for k, v in vocab_dict.items()}
    # del vocab_dict[tokenizer.pad_token]  # remove padding token from vocab, TODO: does this affect performance?
    collection_file = open(data_args.encode_output_path, "w")

    pbar_step = 100
    pbar = tqdm(encode_loader)
    for batch_idx, (batch_ids, batch) in enumerate(encode_loader):
        if batch_idx % pbar_step == 0:
            pbar.update(pbar_step)
        
        lookup_indices.extend(batch_ids)
        with torch.cuda.amp.autocast() if training_args.fp16 else nullcontext():  # if bf16, what will happen?
            with torch.no_grad():
                for k, v in batch.items():
                    batch[k] = v.to(training_args.device)
                if data_args.encode_is_query:
                    model_output: EncoderOutput = model(query=batch)
                    reps = model_output.q_reps.cpu().detach()  # torch.tensor
                else:
                    model_output: EncoderOutput = model(passage=batch)
                    reps = model_output.p_reps.cpu().detach()  # torch.tensor
                
                # print(torch.count_nonzero(reps, dim=1))
                for rep, id_ in zip(reps, batch_ids):

                    if data_args.encode_is_query:
                        topk_values, topk_indices = torch.topk(
                            rep, 1024
                        )  # this is decided intuitively, can be finetuned later
                    else:
                        topk_values, topk_indices = torch.topk(
                            rep, 4096
                        )  # this is decided intuitively, can be finetuned later
                    topk_values, topk_indices, rep = topk_values.numpy(), topk_indices.numpy(), rep.numpy()
                    data = rep[topk_indices]
                    """
                    idx = np.nonzero(rep)
                    # then extract values:
                    data = rep[idx]
                    """

                    data = np.rint(data * 100).astype(int)
                    # print(np.count_nonzero(data))
                    dict_splade = dict()
                    for id_token, value_token in zip(topk_indices, data):
                        if value_token > 0:
                            real_token = vocab_dict[id_token]
                            dict_splade[real_token] = int(value_token)
                    if len(dict_splade.keys()) == 0:
                        print("empty input =>", id_)
                        dict_splade[tokenizer.pad_token] = (
                            1  # in case of empty doc we fill with "[unused993]" token (just to fill
                        )
                        # and avoid issues with anserini), in practice happens just a few times ...
                    if not data_args.encode_is_query:
                        dict_ = dict(id=id_, content="", vector=dict_splade)
                        json_dict = json.dumps(dict_)
                        collection_file.write(json_dict + "\n")
                    else:
                        string_splade = " ".join(
                            [" ".join([str(real_token)] * freq) for real_token, freq in dict_splade.items()]
                        )
                        collection_file.write(str(id_) + "\t" + string_splade + "\n")
    collection_file.close()
    pbar.close()

if __name__ == "__main__":
    main()
