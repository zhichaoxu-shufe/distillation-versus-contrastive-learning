import os
import sys
from argparse import ArgumentParser
from transformers import AutoModel
from transformers import AutoModelForAudioClassification
from transformers import AutoTokenizer
from peft import LoraConfig, PeftModel

parser = ArgumentParser()
parser.add_argument("--lora_name_or_path", type=str, required=True)
parser.add_argument("--tokenizer", type=str)
parser.add_argument("--model_name_or_path", type=str, required=True)
parser.add_argument("--upload_name", type=str, required=True)

args = parser.parse_args()

TRANSFORMER_CLS = AutoModel

HF_TOKEN = ""

if not args.tokenizer:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
else:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

base_model = TRANSFORMER_CLS.from_pretrained(
    args.model_name_or_path,
    num_labels=1
)
lora_config = LoraConfig.from_pretrained(args.lora_name_or_path)
lora_model = PeftModel.from_pretrained(base_model, args.lora_name_or_path, config=lora_config)
lora_model = lora_model.merge_and_unload()
print(lora_model)

lora_model.push_to_hub(args.upload_name, private=True, token=HF_TOKEN)