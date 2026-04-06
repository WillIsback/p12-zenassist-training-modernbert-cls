# ModernBERT-large — Consumer Finance Complaint Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WillisBack/training_cls/blob/main/notebook_modernbert_cls.ipynb)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97-Model-blue)](https://huggingface.co/WillisBack/modernbert-large-consumer-finance-11cls)
[![Dataset on HF](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-green)](https://huggingface.co/datasets/WillisBack/dataset-financial-user-claim)
[![Unsloth Reference](https://img.shields.io/badge/Unsloth-BERT%20Classification-orange)](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/bert_classification.ipynb)

Fine-tune **[ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large)** (~395M params) for
multi-class classification of US consumer finance complaints into **11 consolidated categories**.

> Developed for _Project 12 — "Compare AI Algorithms: Machine Learning vs. LLM"_
> ([OpenClassrooms AI Developer](https://openclassrooms.com/)) by **William Derue**.

## Quick Start

```bash
# Open the notebook directly in Google Colab (recommended)
# or run locally with uv:
uv run --with jupyter jupyter lab
```

The notebook defaults to **dry-run mode** (1,000 samples) so you can validate the pipeline in a few minutes.
Set `DRY_RUN = False` for full training (~6 hours on a single GPU).

## Pre-trained model

Skip training entirely and use the published model:

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="WillisBack/modernbert-large-consumer-finance-11cls")
result = classifier("I was charged an overdraft fee on my checking account")
print(result)  # [{'label': 'Bank account', 'score': 0.95}]
```

## Labels (11 classes)

| #   | Label                   | Original CFPB tags merged                                                    |
| --- | ----------------------- | ---------------------------------------------------------------------------- |
| 0   | Bank account            | Bank account or service, Checking or savings account                         |
| 1   | Consumer Loan           | Consumer Loan                                                                |
| 2   | Credit card             | Credit card, Credit card or prepaid card, Prepaid card                       |
| 3   | Credit reporting        | Credit reporting, credit repair services, or other personal consumer reports |
| 4   | Debt collection         | Debt collection                                                              |
| 5   | Money transfer          | Money transfer, virtual currency, or money service, Money transfers          |
| 6   | Mortgage                | Mortgage                                                                     |
| 7   | Other financial service | Other financial service, Virtual currency                                    |
| 8   | Payday loan             | Payday loan, title loan, or personal loan                                    |
| 9   | Student loan            | Student loan                                                                 |
| 10  | Vehicle loan or lease   | Vehicle loan or lease                                                        |

## Results (Full Training — Run 3)

| Metric        | Value                           |
| ------------- | ------------------------------- |
| F1 macro      | **0.6126**                      |
| Accuracy      | **78.2%**                       |
| Train loss    | 0.9178                          |
| Epochs        | 1.6 (early stopped, patience=3) |
| Training time | ~380 min (RTX 5080)             |
| Dataset       | 293k train / 73k test           |

## Dataset

[**WillisBack/dataset-financial-user-claim**](https://huggingface.co/datasets/WillisBack/dataset-financial-user-claim) — 367,123 cleaned and deduplicated consumer complaints from the [CFPB database](https://www.consumerfinance.gov/data-research/consumer-complaints/).

## Stack

- **Model**: [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large) via [Unsloth](https://github.com/unslothai/unsloth)
- **Training**: Full finetuning (all 395M params), class-weighted `CrossEntropyLoss`, early stopping on F1 macro
- **Framework**: PyTorch + Hugging Face Transformers

## License

MIT
