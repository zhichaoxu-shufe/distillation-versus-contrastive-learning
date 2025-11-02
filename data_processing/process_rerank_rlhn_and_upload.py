import os
import sys
import json
from tqdm import tqdm
from collections import defaultdict

from datasets import load_dataset, Dataset, DatasetDict


def format_pair(query: str, passage: str, title: str, query_prefix: str, passage_prefix: str):
    if title:
        title = title.replace('-', ' ').strip()
    else:
        title = ""
    return f'{query_prefix} {query} {passage_prefix} {title} {passage}'.strip()


def read_jsonl_files_in_dir(directory_path):
    """
    Reads all .jsonl files in the specified directory and returns their contents as a list of dictionaries.

    Args:
        directory_path (str): Path to the directory containing .jsonl files.

    Returns:
        list: A list of dictionaries containing the data from all .jsonl files.
    """
    all_data = defaultdict(dict)
    for filename in tqdm(os.listdir(directory_path)):
        if filename.endswith(".jsonl"):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r', encoding='utf-8') as file:
                for line in file:
                    entry = json.loads(line.strip())
                    query_id = entry.get('query_id')
                    text_id = entry.get('text_id')
                    score = entry.get('score')
                    group = entry.get('group')
                    if query_id and text_id:
                        all_data[query_id][text_id] = {
                            'score': score,
                            'group': group
                        }
    return all_data


input_dir = ""

all_data = read_jsonl_files_in_dir(input_dir)
print(f"length of all_data: {len(all_data)}")

counter = 0
dataset = load_dataset("rlhn/rlhn-680K", split="train")
for entry in tqdm(dataset):
    query_id = entry['query_id']
    if query_id not in all_data:
        print(f"query_id {query_id} not found")
        counter += 1

print(f"Number of queries not found in all_data: {counter}")

res = []
for entry in tqdm(dataset):
    query_id = entry['query_id']
    query = entry['query']
    positive_passages = entry['positive_passages']
    negative_passages = entry['negative_passages']

    passages = []
    scores = []
    for positive_passage in positive_passages:
        docid = positive_passage['docid']
        text = positive_passage['text']
        title = positive_passage['title']
        score = all_data[query_id][docid]['score']
        passages.append({'text': text, 'title': title})
        scores.append(score)
    
    for negative_passage in negative_passages:
        docid = negative_passage['docid']
        text = negative_passage['text']
        title = negative_passage['title']
        score = all_data[query_id][docid]['score']
        passages.append({'text': text, 'title': title})
        scores.append(score)
    
    new_entry = {
        "query_id": query_id,
        "query": query,
        "passages": passages,
        "scores": scores
    }
    res.append(new_entry)

print(len(res))

new_dataset = Dataset.from_list(res)
new_dataset = DatasetDict({"train": new_dataset})
hf_token = ""
new_dataset.push_to_hub("", private=True, token=hf_token)

