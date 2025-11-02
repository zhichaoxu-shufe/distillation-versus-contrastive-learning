# Distillation versus Contrastive Learning

This repository contains the code and experiments for the paper "Distillation versus Contrastive Learning: How to Train Your Rerankers" - in proceedings of IJCNLP-AACL 2025 Findings. The repository implements a complete pipeline for training retrieval and reranking models using both contrastive learning and knowledge distillation approaches.

> **Built on [Tevatron 2.0](https://github.com/texttron/tevatron)**: This repository leverages the Tevatron 2.0 toolkit, a unified document retrieval framework across scale, language, and modality.

## Pipeline Overview

The pipeline implements two key experimental approaches from our paper:

```
Stage 1: Train Retrieval Model (Contrastive Learning)
    ↓
Stage 2: Encode & Retrieve
    ↓
    ├─→ Hard Negative Mining (MS MARCO only)
    │
    └─→ Curate Distillation Training Set (MS MARCO + RLHN)
    ↓
Stage 3: Train Reranking Model
```

### Stage 1: Train Retrieval Model with Contrastive Learning

Train a dense retrieval model using contrastive learning on query-passage pairs. The model learns to encode queries and passages into a shared embedding space.

**Key Scripts:**
- `experiments/train_scripts/train_repqwen_rlhn.sh` - Train RepQwen retrieval model on RLHN
- `experiments/train_scripts/train_repqwen_mainline.sh` - Train RepQwen on MS MARCO
- `experiments/train_scripts/train_repllama3_rlhn.sh` - Train RepLLaMA3 retrieval model on RLHN
- `experiments/train_scripts/train_repllama3_mainline.sh` - Train RepLLaMA3 on MS MARCO

**Pre-trained Checkpoints:**
- [`brutusxu/RepQwen2.5-7B`](https://huggingface.co/brutusxu/RepQwen2.5-7B) - Retrieval model trained on MS MARCO
- [`brutusxu/RepQwen2.5-7B-rlhn`](https://huggingface.co/brutusxu/RepQwen2.5-7B-rlhn) - Retrieval model trained on RLHN dataset

**Configuration Example:**
```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-7B
DATASET=rlhn/rlhn-680K              # or Tevatron/msmarco-passage-aug
OUTPUT_DIR=${WORKSPACE_DIR}/models/repqwen_rlhn
```

### Stage 2: Encode, Retrieve & Prepare Training Data

This stage serves two purposes in the paper's experiments:

#### 2a. Hard Negative Mining (MS MARCO Only)
Mine hard negatives from MS MARCO retrieval results to train reranking models with contrastive learning.

1. Encode the MS MARCO passage collection into dense embeddings
2. Encode MS MARCO queries
3. Perform retrieval to get ranked lists
4. Use top-k retrieved passages as hard negatives for reranking training

**Scripts:**
- `experiments/eval_scripts/encode_msmarco_repqwen.sh` - Encode MS MARCO with RepQwen
- `experiments/eval_scripts/encode_msmarco_e5_base_v2.sh` - Encode MS MARCO with E5 baseline
- `experiments/eval_scripts/prepare_rerank_files.sh` - Prepare reranking files from retrieval results

**Data Processing Scripts:**
- `data_processing/prepare_rlhn_labeling.sh` - Prepare RLHN dataset for labeling
- `data_processing/prepare_beir_rerank.sh` - Prepare BEIR datasets for reranking

See the [data_processing README](data_processing/README.md) for detailed information about data preparation.

#### 2b. Curate Distillation Training Set (MS MARCO + RLHN)
Create distillation training datasets using teacher model scores for both MS MARCO and RLHN datasets.

**Pre-processed Datasets:**
- [`brutusxu/msmarco-passage-rerank-distil-qwen`](https://huggingface.co/datasets/brutusxu/msmarco-passage-rerank-distil-qwen) - MS MARCO distillation dataset with Qwen teacher scores
- [`brutusxu/msmarco-passage-rerank-qwen`](https://huggingface.co/datasets/brutusxu/msmarco-passage-rerank-qwen) - MS MARCO reranking dataset with Qwen
- [`brutusxu/rlhn-rerank-distil`](https://huggingface.co/datasets/brutusxu/rlhn-rerank-distil) - RLHN distillation dataset

**Data Processing Scripts:**
- `data_processing/process_rerank_dataset.py` - Process reranking datasets
- `data_processing/process_rerank_distil_dataset.py` - Process distillation datasets
- `data_processing/process_rerank_rlhn_and_upload.py` - Process RLHN reranking data and upload

**BEIR Encoding Scripts (for evaluation):**
- `experiments/eval_scripts/encode_beir_repqwen.sh` - Encode BEIR datasets with RepQwen
- `experiments/eval_scripts/encode_beir_e5_base_v2.sh` - Encode BEIR with E5 baseline
- `experiments/eval_scripts/search_beir_repqwen.sh` - Perform search on BEIR datasets

**Key Parameters:**
- `NUM_DEVICES=8` - Number of GPUs for parallel encoding
- `--depth 100` - Number of top passages to retrieve per query
- `--batch_size 64` - Batch size for search

### Stage 3: Train Reranking Models

Train reranking models using either:
- **Hard negatives** mined from retrieval results (MS MARCO only)
- **Distillation** from teacher model scores (MS MARCO + RLHN)

**Training Scripts:**

*Cross-Encoder Reranking (with Hard Negatives):*
- `experiments/train_scripts/train_qwen_rerank.sh` - Train Qwen reranker on MS MARCO
- `experiments/train_scripts/train_qwen_rerank_rlhn.sh` - Train Qwen reranker with RLHN
- `experiments/train_scripts/train_llama3_rerank.sh` - Train LLaMA3 reranker on MS MARCO
- `experiments/train_scripts/train_gemma_rerank_rlhn.sh` - Train Gemma reranker with RLHN

*Distillation-based Training:*
- `experiments/train_scripts/train_qwen_distil.sh` - Knowledge distillation for Qwen (MS MARCO)
- `experiments/train_scripts/train_qwen_distil_rlhn.sh` - Knowledge distillation for Qwen (RLHN)
- `experiments/train_scripts/train_llama3_distil.sh` - Knowledge distillation for LLaMA3 (MS MARCO)

**Reranking Evaluation Scripts:**
- `experiments/eval_scripts/run_rerank_beir_single.sh` - Rerank single BEIR dataset
- `experiments/eval_scripts/run_rerank_beir_loop.sh` - Rerank multiple BEIR datasets
- `experiments/eval_scripts/run_rerank_msmarco.sh` - Rerank MS MARCO dev set
- `experiments/eval_scripts/run_rerank_msmarco_multi.sh` - Rerank with multiple checkpoints

## Repository Structure

```
distillation-vs-contrastive-learning/
├── experiments/                # Training and evaluation scripts
│   ├── train_scripts/             # Model training scripts
│   │   ├── train_repqwen_*.sh        # RepQwen retrieval training
│   │   ├── train_repllama3_*.sh      # RepLLaMA3 retrieval training
│   │   ├── train_qwen_*.sh           # Qwen reranking training
│   │   ├── train_llama3_*.sh         # LLaMA3 reranking training
│   │   └── train_gemma_*.sh          # Gemma reranking training
│   │
│   └── eval_scripts/              # Evaluation and encoding scripts
│       ├── encode_*.sh               # Corpus/query encoding scripts
│       ├── run_rerank_*.sh           # Reranking inference scripts
│       ├── search_*.sh               # Search/retrieval scripts
│       ├── eval_*.sh                 # Evaluation scripts
│       ├── batch_job_submission.sh   # Batch job submission
│       └── eval_src/                 # Evaluation utilities
│
├── data_processing/            # Data preparation and processing
│   ├── prepare_rlhn_labeling.sh      # Prepare RLHN data
│   ├── prepare_beir_rerank.sh        # Prepare BEIR data
│   ├── process_rerank_dataset.py     # Process reranking datasets
│   ├── process_rerank_distil_dataset.py  # Process distillation datasets
│   ├── process_rerank_rlhn_and_upload.py # Process and upload RLHN data
│   ├── merge_model_and_upload.py     # Merge models and upload
│   └── README.md                      # Data processing documentation
│
├── src/                        # Source code (Tevatron toolkit)
├── deepspeed/                  # DeepSpeed configurations
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup
└── README.md                   # This file
```

## Setup and Installation

### 1. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Install this package in editable mode
pip install -e .
```

This will install all necessary packages including:
- Tevatron toolkit (from this repository)
- PyTorch with CUDA support
- DeepSpeed for distributed training
- Transformers and PEFT for model training
- FAISS for efficient similarity search
- Dataset libraries and evaluation tools

### 2. Set Environment Variables

Before running scripts, set up the following directories:

```bash
# Set your workspace directory
export WORKSPACE_DIR=${HOME}/workspace

# Create required directories
mkdir -p ${WORKSPACE_DIR}/models      # For trained model checkpoints
mkdir -p ${WORKSPACE_DIR}/corpus      # For encoded embeddings and search results
mkdir -p eval_output                   # For evaluation results
```

### 3. DeepSpeed Configuration

The scripts use DeepSpeed for distributed training:
- Zero-2 config: `deepspeed/ds_zero2_config.json` (for reranking)
- Zero-3 config: `deepspeed/ds_zero3_config.json` (for retrieval)

Ensure these configuration files exist in the `deepspeed/` directory.

### 4. Datasets

**Built-in Datasets:**
- MS MARCO: `Tevatron/msmarco-passage`, `Tevatron/msmarco-passage-aug`
- BEIR: `Tevatron/beir`, `Tevatron/beir-corpus`
- RLHN: `rlhn/rlhn-680K`

**Pre-processed Distillation Datasets:**
- `brutusxu/rlhn-rerank-distil`
- `brutusxu/msmarco-passage-rerank-distil-qwen`
- `brutusxu/msmarco-passage-rerank-qwen`

## Usage Examples

### Example 1: Complete Pipeline for RepQwen

**Step 1: Train Retrieval Model**
```bash
bash experiments/train_scripts/train_repqwen_rlhn.sh
```

Or use pre-trained checkpoint:
```bash
# Download from HuggingFace
MODEL_PATH=brutusxu/RepQwen2.5-7B-rlhn
```

**Step 2: Encode MS MARCO Corpus**
```bash
bash experiments/eval_scripts/encode_msmarco_repqwen.sh
```

**Step 3: Encode BEIR Datasets and Retrieve**
```bash
bash experiments/eval_scripts/encode_beir_repqwen.sh
```

**Step 4: Prepare Training Data**

For hard negative mining (MS MARCO):
```bash
bash experiments/eval_scripts/prepare_rerank_files.sh
```

For distillation training, use pre-processed datasets:
- `brutusxu/msmarco-passage-rerank-distil-qwen`
- `brutusxu/rlhn-rerank-distil`

Or process your own datasets (see [data_processing/README.md](data_processing/README.md)):
```bash
python data_processing/process_rerank_distil_dataset.py --help
```

**Step 5: Train Reranking Model**

With hard negatives:
```bash
bash experiments/train_scripts/train_qwen_rerank_rlhn.sh
```

With distillation:
```bash
bash experiments/train_scripts/train_qwen_distil_rlhn.sh
```

**Step 6: Evaluate Reranking**
```bash
bash experiments/eval_scripts/run_rerank_msmarco.sh
```

### Example 2: BEIR Evaluation

**Single Dataset:**
```bash
bash experiments/eval_scripts/run_rerank_beir_single.sh climate-fever
```

**Multiple Datasets (Loop):**
```bash
bash experiments/eval_scripts/run_rerank_beir_loop.sh
```

**Batch Submission (for cluster environments):**
```bash
bash experiments/eval_scripts/batch_job_submission.sh
```

### Example 3: Evaluate Intermediate Checkpoints

**MS MARCO:**
```bash
# Set checkpoint number
CHECKPOINT=1000
bash experiments/eval_scripts/run_rerank_msmarco_intermediate.sh
```

**BEIR:**
```bash
CHECKPOINT=1000
bash experiments/eval_scripts/run_rerank_beir_single_intermediate.sh climate-fever
```

## Training Strategies

### 1. Hard Negative Mining (MS MARCO)
Uses hard negatives mined from retrieval results for contrastive learning on MS MARCO dataset.

**Scripts:** `experiments/train_scripts/train_*_rerank*.sh`

### 2. Knowledge Distillation (MS MARCO + RLHN)
Distills knowledge from a larger teacher model into a smaller student model. Applied to both MS MARCO and RLHN datasets.

**Scripts:** `experiments/train_scripts/train_*_distil*.sh`

**Pre-processed Datasets:**
- `brutusxu/msmarco-passage-rerank-distil-qwen` (MS MARCO)
- `brutusxu/rlhn-rerank-distil` (RLHN)

### 3. Mainline Training
Standard contrastive learning without specialized hard negative mining.

**Scripts:** `experiments/train_scripts/train_*_mainline.sh`

## Model Architecture

### Retrieval Models (Dense Encoders)
- **RepQwen**: Based on Qwen2.5 (0.5B, 3B, 7B variants)
- **RepLLaMA3**: Based on LLaMA-3.1-8B
- Uses LoRA for efficient fine-tuning
- Pooling: EOS token pooling
- Training: Contrastive learning with in-batch negatives

### Reranking Models (Cross-Encoders)
- **RankQwen**: Based on Qwen2.5 (0.5B, 3B variants)
- **RankLLaMA3**: Based on LLaMA-3.1-8B
- **RankGemma**: Based on RecurrentGemma-2B
- Uses LoRA for efficient fine-tuning
- Training: Pairwise or listwise ranking loss

## Evaluation Metrics

### MS MARCO Dev Set
- **MRR@10**: Mean Reciprocal Rank at 10
- **Recall@100**: Recall at 100
- **Recall@1000**: Recall at 1000

### BEIR Benchmark
- **NDCG@10**: Normalized Discounted Cumulative Gain at 10
- Per-dataset evaluation across 13 datasets

### TREC DL (Deep Learning Track)
- **NDCG@10**: For DL19 and DL20 test sets
- **Recall@100**: For DL19 and DL20 test sets

## Distributed Training

All training scripts support multi-GPU training via DeepSpeed:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  # 8 GPUs

deepspeed --module tevatron.retriever.driver.train \
  --deepspeed deepspeed/ds_zero3_config.json \
  ...
```

## Output Structure

After running the pipeline, expect the following structure:

```
${WORKSPACE_DIR}/
├── models/
│   ├── repqwen_rlhn/                    # Trained retrieval model
│   │   ├── checkpoint-1000/
│   │   └── ...
│   └── model_rankqwen_3b_distil_rlhn/  # Trained reranking model
│       ├── checkpoint-200/
│       └── ...
│
└── corpus/
    ├── msmarco_passage_repqwen_rlhn/    # MS MARCO encodings
    │   ├── corpus_*.pkl
    │   ├── queries_*.pkl
    │   └── rank.dev.text
    │
    └── beir_embedding_repqwen_rlhn_*/   # BEIR encodings (per dataset)
        ├── corpus_*.pkl
        ├── queries_*.pkl
        ├── rank.*.text
        └── rerank.*.text
```

## Troubleshooting

### Common Issues

1. **Out of Memory (OOM)**
   - Reduce `per_device_train_batch_size` or `per_device_eval_batch_size`
   - Increase `gradient_accumulation_steps`
   - Enable `gradient_checkpointing`

2. **Slow Encoding**
   - Increase `NUM_DEVICES` to use more GPUs in parallel
   - Adjust `dataset_number_of_shards` to match GPU count

3. **Path Issues**
   - Ensure `${WORKSPACE_DIR}` is set correctly
   - Verify all required directories exist

4. **DeepSpeed Issues**
   - Check DeepSpeed configuration files exist in `deepspeed/` directory
   - Ensure DeepSpeed is properly installed via `requirements.txt`

5. **Dependencies**
   - If you encounter missing packages, ensure you've run `pip install -r requirements.txt`
   - Make sure to install the package itself with `pip install -e .`

## Citation

If you use this code or models, please cite:

```bibtex
@misc{xu2025distillationversuscontrastivelearning,
      title={Distillation versus Contrastive Learning: How to Train Your Rerankers}, 
      author={Zhichao Xu and Zhiqi Huang and Shengyao Zhuang and Vivek Srikumar},
      year={2025},
      eprint={2507.08336},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.08336}, 
}
```

And the Tevatron toolkit:

```bibtex
@article{Gao2022TevatronAE,
  title={Tevatron: An Efficient and Flexible Toolkit for Dense Retrieval},
  author={Luyu Gao and Xueguang Ma and Jimmy J. Lin and Jamie Callan},
  journal={ArXiv},
  year={2022},
  volume={abs/2203.05765}
}

@article{ma2025tevatron,
  title={Tevatron 2.0: Unified Document Retrieval Toolkit across Scale, Language, and Modality},
  author={Ma, Xueguang and Gao, Luyu and Zhuang, Shengyao and Zhan, Jiaqi Samantha and Callan, Jamie and Lin, Jimmy},
  journal={arXiv preprint arXiv:2505.02466},
  year={2025}
}
```

## Acknowledgements

This repository is built on the [Tevatron 2.0](https://github.com/texttron/tevatron) toolkit. We thank the Tevatron team for their excellent work on unified document retrieval.

## License

This project is licensed under the Apache 2.0 License.
