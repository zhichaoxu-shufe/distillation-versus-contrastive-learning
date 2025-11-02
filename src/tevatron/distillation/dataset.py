import os
import sys
import random 
import logging
from typing import List, Tuple
from dataclasses import dataclass
from datasets import load_dataset
import torch
from torch.utils.data import Dataset

from transformers import PreTrainedTokenizer
from tevatron.reranker.arguments import DataArguments

HF_TOKEN = ""

logger = logging.getLogger(__name__)

def format_pair(query: str, passage: str, title: str, query_prefix: str, passage_prefix: str):
    if title:
        title = title.replace('-', ' ').strip()
    else:
        title = ""
    return f'{query_prefix} {query} {passage_prefix} {title} {passage}'.strip()

class RerankerDistilTrainDataset(Dataset):
    def __init__(self, data_args: DataArguments, trainer = None):
        self.data_args = data_args
        self.train_data = load_dataset(
            self.data_args.dataset_name,
            self.data_args.dataset_config,
            data_files=self.data_args.dataset_path,
            split=self.data_args.dataset_split,
            cache_dir=self.data_args.dataset_cache_dir,
            token=HF_TOKEN
        )
        if self.data_args.dataset_number_of_shards > 1:
            self.encode_data = self.encode_data.shard(
                num_shards=self.data_args.dataset_number_of_shards,
                index=self.data_args.dataset_shard_index,
            )
        self.trainer = trainer

    def __len__(self):
        return len(self.train_data)

    def __getitem__(self, item) -> Tuple[str, List[str]]:
        group = self.train_data[item]
        epoch = int(self.trainer.state.epoch)

        _hashed_seed = hash(item + self.trainer.args.seed)

        query = group['query']
        group_passages = group['passages']
        passage_scores = group['scores']
        formated_pair = []

        group_size = self.data_args.train_group_size

        # Pair passages with scores
        passages_with_scores = list(zip(group_passages, passage_scores))

        if len(passages_with_scores) < group_size:
            # Not enough passages → sample with replacement
            sampled = random.choices(passages_with_scores, k=group_size)
        elif self.data_args.negative_passage_no_shuffle:
            # No shuffle → just take first N
            sampled = passages_with_scores[:group_size]
        else:
            # Shuffle with deterministic seed & offset (as before)
            _offset = epoch * group_size % len(passages_with_scores)
            sampled = [x for x in passages_with_scores]
            random.Random(_hashed_seed).shuffle(sampled)
            sampled = sampled * 2  # Duplicate to avoid running out
            sampled = sampled[_offset: _offset + group_size]

        # Separate back into passages and scores
        selected_passages = [p for p, s in sampled]
        selected_scores = [s for p, s in sampled]

        # Format pairs for training
        for psg in selected_passages:
            formated_pair.append(format_pair(
                query,
                psg['text'],
                psg['title'],
                self.data_args.query_prefix,
                self.data_args.passage_prefix
            ))

        # Return or use both as needed
        return formated_pair, selected_scores

@dataclass
class RerankerDistilTrainCollator:
    data_args: DataArguments
    tokenizer: PreTrainedTokenizer

    def __call__(self, features):
        """
        Collate function for training.
        :param features: list of pairs and list of scores
        :return: tokenized pairs
        """
        all_pairs = []
        all_scores = []
        
        # Extract pairs and scores from features
        for pairs, scores in features:
            all_pairs.extend(pairs)
            all_scores.extend(scores)

        tokenized_pairs = self.tokenizer(
            all_pairs,
            padding=False, 
            truncation=True,
            max_length=self.data_args.rerank_max_len-1 if self.data_args.append_eos_token else self.data_args.rerank_max_len,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=True,
        )

        if self.data_args.append_eos_token:
            tokenized_pairs['input_ids'] = [p + [self.tokenizer.eos_token_id] for p in tokenized_pairs['input_ids']]

        pairs_collated = self.tokenizer.pad(
            tokenized_pairs,
            padding=True, 
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return pairs_collated, torch.FloatTensor(all_scores)