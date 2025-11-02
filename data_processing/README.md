# Data Processing

This directory contains scripts for preparing and processing datasets for the reranking experiments. These scripts handle data preparation for both hard negative mining (MS MARCO) and knowledge distillation training (MS MARCO + RLHN).

## Overview

The data processing pipeline converts raw retrieval results and relevance judgments into formatted training datasets suitable for reranking models. This includes:

1. **Hard Negative Mining**: Mining hard negatives from retrieval results for contrastive learning
2. **Distillation Dataset Creation**: Creating datasets with teacher model scores for knowledge distillation
3. **Dataset Uploading**: Uploading processed datasets to HuggingFace Hub
4. **Model Merging**: Merging LoRA adapters with base models for deployment

## Scripts

### 1. `process_rerank_dataset.py`

**Purpose**: Process MS MARCO retrieval results to create hard negative training datasets for reranking models.

**Workflow**:
1. Load retrieval ranklist (top-k retrieved passages per query)
2. Load MS MARCO train queries and qrels (relevance judgments)
3. Sample hard negatives from top-k retrieved passages (excluding positives)
4. Format data with query text and passage content
5. Upload to HuggingFace Hub

**Usage**:
```bash
python data_processing/process_rerank_dataset.py \
  --ranklist ${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen/rank.train.text \
  --num_negatives 31 \
  --depth 200
```

**Parameters**:
- `--ranklist`: Path to retrieval results file (format: `qid \t pid \t rank`)
- `--num_negatives`: Number of hard negatives to sample per query (default: 31)
- `--depth`: Consider top-k passages from retrieval results (default: 200)

**Output Format**:
```json
{
  "query_id": "...",
  "query": "query text",
  "positive_passages": [{"text": "...", "title": "..."}, ...],
  "negative_passages": [{"text": "...", "title": "..."}, ...]
}
```

### 2. `process_rerank_distil_dataset.py`

**Purpose**: Create knowledge distillation training datasets by scoring query-passage pairs with a teacher model.

**Workflow**:
1. Load retrieval ranklist
2. Load queries and passages from MS MARCO
3. Score all query-passage pairs using a teacher reranking model
4. Create dataset with teacher scores for distillation
5. Upload to HuggingFace Hub

**Usage**:
```bash
python data_processing/process_rerank_distil_dataset.py \
  --ranklist ${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen/rank.train.text \
  --teacher_model brutusxu/RankQwen2.5-7B \
  --depth 200 \
  --output_dataset brutusxu/msmarco-passage-rerank-distil-qwen
```

**Parameters**:
- `--ranklist`: Path to retrieval results file
- `--teacher_model`: HuggingFace model ID for the teacher reranking model
- `--depth`: Number of passages to score per query
- `--output_dataset`: HuggingFace dataset ID for upload

**Output Format**:
```json
{
  "query_id": "...",
  "query": "query text",
  "positive_passages": [{"text": "...", "title": "...", "score": 0.95}, ...],
  "negative_passages": [{"text": "...", "title": "...", "score": 0.23}, ...]
}
```

### 3. `process_rerank_rlhn_and_upload.py`

**Purpose**: Process RLHN dataset retrieval results for reranking with knowledge distillation.

**Workflow**:
1. Load RLHN retrieval ranklist
2. Load RLHN queries and corpus
3. Score query-passage pairs with teacher model
4. Create distillation dataset for RLHN
5. Upload to HuggingFace Hub

**Usage**:
```bash
python data_processing/process_rerank_rlhn_and_upload.py \
  --ranklist ${WORKSPACE_DIR}/corpus/rlhn_repqwen/rank.text \
  --teacher_model brutusxu/RankQwen2.5-7B \
  --depth 200
```

**Note**: This script follows similar logic to `process_rerank_distil_dataset.py` but is specifically adapted for the RLHN dataset structure.

### 4. `prepare_rlhn_labeling.sh`

**Purpose**: Prepare RLHN dataset files for labeling or processing.

**Workflow**:
- Downloads or prepares RLHN dataset components
- Formats data for subsequent processing steps

**Usage**:
```bash
bash data_processing/prepare_rlhn_labeling.sh
```

### 5. `prepare_beir_rerank.sh`

**Purpose**: Prepare BEIR datasets for reranking evaluation.

**Workflow**:
- Downloads BEIR datasets
- Formats query-passage pairs for reranking
- Prepares data for evaluation scripts

**Usage**:
```bash
bash data_processing/prepare_beir_rerank.sh
```

### 6. `prepare_rerank_file.py`

**Purpose**: Convert retrieval results into reranking input format.

**Workflow**:
- Reads retrieval ranklist
- Loads corresponding queries and passages
- Formats data for reranking model input
- Saves formatted data as JSON/JSONL

**Usage**:
```bash
python data_processing/prepare_rerank_file.py \
  --ranklist ${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen/rank.dev.text \
  --output rerank_input.jsonl
```

### 7. `split_jsonl.py`

**Purpose**: Split large JSONL files into smaller chunks for parallel processing.

**Usage**:
```bash
python data_processing/split_jsonl.py \
  --input large_dataset.jsonl \
  --output_dir chunks/ \
  --num_chunks 10
```

### 8. `merge_model_and_upload.py`

**Purpose**: Merge LoRA adapters with base models and upload to HuggingFace Hub.

**Workflow**:
1. Load base model (e.g., Qwen2.5-7B)
2. Load LoRA adapters from checkpoint
3. Merge adapters into base model
4. Save merged model
5. Upload to HuggingFace Hub

**Usage**:
```bash
python data_processing/merge_model_and_upload.py \
  --base_model Qwen/Qwen2.5-7B \
  --lora_checkpoint ${WORKSPACE_DIR}/models/repqwen_rlhn/checkpoint-1000 \
  --output_model brutusxu/RepQwen2.5-7B-rlhn
```

## Data Processing Workflows

### Workflow 1: Hard Negative Mining (MS MARCO)

For training rerankers with contrastive learning on MS MARCO:

```bash
# Step 1: Encode corpus and retrieve (using experiments/ scripts)
bash experiments/eval_scripts/encode_msmarco_repqwen.sh

# Step 2: Process retrieval results into training dataset
python data_processing/process_rerank_dataset.py \
  --ranklist ${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen/rank.train.text \
  --num_negatives 31 \
  --depth 200

# The script will upload to HuggingFace Hub
# Output: Hard negative training dataset
```

### Workflow 2: Knowledge Distillation (MS MARCO)

For creating distillation datasets with teacher scores on MS MARCO:

```bash
# Step 1: Encode corpus and retrieve (using experiments/ scripts)
bash experiments/eval_scripts/encode_msmarco_repqwen.sh

# Step 2: Create distillation dataset with teacher scores
python data_processing/process_rerank_distil_dataset.py \
  --ranklist ${WORKSPACE_DIR}/corpus/msmarco_passage_repqwen/rank.train.text \
  --teacher_model brutusxu/RankQwen2.5-7B \
  --depth 200 \
  --output_dataset brutusxu/msmarco-passage-rerank-distil-qwen

# Output: Distillation dataset with teacher scores
```

### Workflow 3: Knowledge Distillation (RLHN)

For creating distillation datasets with teacher scores on RLHN:

```bash
# Step 1: Prepare RLHN data
bash data_processing/prepare_rlhn_labeling.sh

# Step 2: Encode corpus and retrieve (using experiments/ scripts)
bash experiments/eval_scripts/encode_rlhn_repqwen.sh

# Step 3: Create distillation dataset with teacher scores
python data_processing/process_rerank_rlhn_and_upload.py \
  --ranklist ${WORKSPACE_DIR}/corpus/rlhn_repqwen/rank.text \
  --teacher_model brutusxu/RankQwen2.5-7B \
  --depth 200

# Output: RLHN distillation dataset
```

### Workflow 4: BEIR Reranking Preparation

For preparing BEIR datasets for evaluation:

```bash
# Prepare BEIR datasets
bash data_processing/prepare_beir_rerank.sh

# Convert retrieval results to reranking format
python data_processing/prepare_rerank_file.py \
  --ranklist ${WORKSPACE_DIR}/corpus/beir_embedding_repqwen_climate-fever/rank.test.text \
  --output rerank_climate_fever.jsonl
```

### Workflow 5: Model Merging and Deployment

For merging LoRA models and preparing for deployment:

```bash
# Merge LoRA adapter with base model
python data_processing/merge_model_and_upload.py \
  --base_model Qwen/Qwen2.5-7B \
  --lora_checkpoint ${WORKSPACE_DIR}/models/repqwen_rlhn/checkpoint-1000 \
  --output_model brutusxu/RepQwen2.5-7B-rlhn

# The merged model will be uploaded to HuggingFace Hub
```

## Key Concepts

### Hard Negative Mining
- **Purpose**: Create challenging training examples for contrastive learning
- **Method**: Sample non-relevant passages from top-k retrieval results
- **Dataset**: MS MARCO only (as per paper)
- **Use Case**: Training rerankers with contrastive loss

### Knowledge Distillation
- **Purpose**: Transfer knowledge from large teacher model to smaller student
- **Method**: Use teacher model scores as soft labels for training
- **Datasets**: Both MS MARCO and RLHN (as per paper)
- **Use Case**: Training efficient rerankers with distillation loss

### Data Format Requirements

All processed datasets follow a consistent format:

```json
{
  "query_id": "unique_query_identifier",
  "query": "query text string",
  "positive_passages": [
    {
      "text": "passage text",
      "title": "passage title (optional)",
      "score": 0.95  // only for distillation datasets
    }
  ],
  "negative_passages": [
    {
      "text": "passage text",
      "title": "passage title (optional)",
      "score": 0.23  // only for distillation datasets
    }
  ]
}
```

## Common Parameters

- **`--ranklist`**: Path to retrieval results (format: `query_id \t passage_id \t rank`)
- **`--depth`**: Number of top passages to consider from retrieval results
- **`--num_negatives`**: Number of hard negatives to sample per query
- **`--teacher_model`**: HuggingFace model ID for teacher reranking model
- **`--output_dataset`**: HuggingFace dataset ID for uploading processed data

## Pre-processed Datasets

Instead of running these processing scripts yourself, you can use our pre-processed datasets:

- [`brutusxu/msmarco-passage-rerank-distil-qwen`](https://huggingface.co/datasets/brutusxu/msmarco-passage-rerank-distil-qwen) - MS MARCO distillation with Qwen teacher
- [`brutusxu/msmarco-passage-rerank-qwen`](https://huggingface.co/datasets/brutusxu/msmarco-passage-rerank-qwen) - MS MARCO hard negatives
- [`brutusxu/rlhn-rerank-distil`](https://huggingface.co/datasets/brutusxu/rlhn-rerank-distil) - RLHN distillation dataset

## Notes

- **HuggingFace Token**: Most upload scripts require a HuggingFace token with write access. Set it in the scripts or pass as environment variable.
- **GPU Requirements**: Teacher scoring for distillation requires GPU resources.
- **Disk Space**: Processing large datasets requires substantial disk space for intermediate files.
- **Memory**: Loading full MS MARCO corpus requires ~10GB RAM.

## Troubleshooting

**Issue**: Out of memory when loading corpus
- **Solution**: Process in batches or use a machine with more RAM

**Issue**: Teacher model scoring is slow
- **Solution**: Use multiple GPUs or reduce batch size

**Issue**: Upload to HuggingFace fails
- **Solution**: Check your token permissions and network connection

**Issue**: Missing passage content in output
- **Solution**: Ensure corpus files are properly downloaded and accessible

## Dependencies

All dependencies are installed via the main `requirements.txt`:
```bash
pip install -r ../requirements.txt
```

Key packages used:
- `datasets`: HuggingFace datasets library
- `ir_datasets`: Information retrieval datasets
- `transformers`: For loading models
- `torch`: PyTorch for model inference
