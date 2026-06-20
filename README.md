# Medical RAFT Fine-Tuning Pipeline

End-to-end implementation of **Retrieval-Augmented Fine-Tuning (RAFT)** on medical Q&A datasets using LLaMA 3.2-3B, QLoRA, LlamaIndex, and ChromaDB.

RAFT teaches language models to read retrieved documents critically — identifying relevant context while ignoring distractors — before generating grounded, reasoning-backed answers.

---

## Results

Evaluated on 50 PubMedQA examples vs base LLaMA 3.2-3B (same RAG pipeline, no fine-tuning):

| Metric | RAFT Model | Base Model | Delta |
|---|---|---|---|
| Accuracy | 66.0% | 64.0% | +2.0% |
| Format compliance | 100.0% | 100.0% | +0.0% |
| **Document grounding** | **100.0%** | **48.0%** | **+52.0%** |

Key finding: RAFT fine-tuning achieves **+52% improvement in document grounding** — the model consistently reads and cites retrieved documents rather than ignoring them.

---

## Architecture

```
Stage 1 — Data Collection
    PubMedQA + MedQA (USMLE) + MedMCQA → 194,000 total examples

Stage 2 — Synthetic RAFT Data Generation
    4,000 training examples in RAFT format
    80% oracle (question + golden doc + 3 distractors)
    20% distractor-only (teaches parametric fallback)
    Chain-of-thought answers in <THINKING> + <ANSWER> format

Stage 3 — QLoRA Fine-Tuning
    Base model : meta-llama/Llama-3.2-3B-Instruct
    Quantization: 4-bit NF4 (BitsAndBytes)
    LoRA        : r=16, alpha=32, 0.75% trainable params (~24M)
    Training    : 1 epoch, 3,600 examples, ~5hrs on Kaggle T4 x2
    Loss        : 1.225 → 1.133 (validation)

Stage 4 — RAG Inference Pipeline
    Embedder   : BAAI/bge-small-en-v1.5
    Vector DB  : ChromaDB (1,000 PubMedQA abstracts)
    Retrieval  : top-3 semantic search
    Generation : fine-tuned LLaMA with RAFT prompt

Stage 5 — Evaluation
    50 PubMedQA examples
    Metrics: accuracy, format compliance, document grounding
```

---

## Models & Datasets

| Resource | Link |
|---|---|
| Fine-tuned LoRA adapters | [anay13/raft-medical-llama3](https://huggingface.co/anay13/raft-medical-llama3) |
| RAFT training dataset | [anay13/raft-medical-dataset](https://huggingface.co/datasets/anay13/raft-medical-dataset) |
| Base model | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |

---

## Tech Stack

- **Training**: PyTorch, HuggingFace Transformers, PEFT, TRL, BitsAndBytes
- **RAG**: LlamaIndex, ChromaDB, sentence-transformers (BAAI/bge-small)
- **Data**: HuggingFace Datasets (PubMedQA, MedQA-USMLE, MedMCQA)
- **Compute**: Kaggle (2× Tesla T4 GPUs, 30GB VRAM total)
- **Storage**: HuggingFace Hub (model + dataset)

---

## Notebooks

| Notebook | Description |
|---|---|
| [01_data_preparation.ipynb](notebooks/01_data_preparation.ipynb) | Download and save medical datasets |
| [02_synthetic_data_generation.ipynb](notebooks/02_synthetic_data_generation.ipynb) | Build RAFT training examples |
| [03_qlora_finetuning.ipynb](notebooks/03_qlora_finetuning.ipynb) | QLoRA fine-tuning on LLaMA 3.2-3B |
| [04_rag_inference_pipeline.ipynb](notebooks/04_rag_inference_pipeline.ipynb) | ChromaDB + fine-tuned model inference |
| [05_evaluation.ipynb](notebooks/05_evaluation.ipynb) | RAFT vs base model comparison |

---

## Setup

All notebooks are designed to run on **Kaggle** (free GPU, T4 x2).

1. Create a Kaggle notebook with GPU T4 x2 and Persistence set to `Files only`
2. Add `HF_TOKEN` to Kaggle Secrets
3. Run notebooks in order (01 → 05)

---

## What is RAFT?

RAFT (Retrieval-Augmented Fine-Tuning) is a training technique that teaches LLMs to:
1. Read a set of retrieved documents (including distractors)
2. Identify which document contains the relevant information
3. Cite that document in a chain-of-thought before answering

Unlike standard RAG (no fine-tuning), RAFT models are explicitly trained on this document-reading behavior, resulting in higher grounding and faithfulness.

Reference: [RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131)
