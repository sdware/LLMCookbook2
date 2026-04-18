# Extremism Detection — LLM Workshop Project

Binary classification of social media comments as `extremist` / `not_extremist`. 2

## Dataset
`ucberkeley-dlab/measuring-hate-speech` (HuggingFace)
- ~40k annotated social media comments
- We sample 200 balanced examples (100 per class)
- Label rule: `hate_speech_score > 0.5` → `extremist`

## Notebooks

| # | File | Stage | What it does |
|---|---|---|---|
| 1 | `nb01_data_preparation.ipynb` | Data prep | Load, label, EDA, split, export JSONL |
| 2 | `nb02_prompting.ipynb` | Prompting + eval | Zero-shot, few-shot, chain-of-thought with Llama 3.1 |
| 3 | `nb03_finetuning.ipynb` | Fine-tuning + re-eval | Fine-tune DistilBERT, compare vs baseline |

## Data flow

```
nb01  →  extremism_dataset.jsonl
nb02  →  predictions_stage2.csv, metrics_stage2.csv
nb03  →  finetuned_extremism_model/, final_comparison.png
```

## Setup

```bash
pip install datasets pandas scikit-learn matplotlib seaborn transformers torch requests
ollama pull llama3.1
ollama serve
```

## Run order

Always run in order: nb01 → nb02 → nb03
