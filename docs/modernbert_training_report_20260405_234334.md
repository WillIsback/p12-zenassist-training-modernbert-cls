# ModernBERT-large — Training Report

**Date** : 2026-04-05 23:43  
**Run name** : `modernbert-cls-5000-seed3407`  
**Notebook** : `notebook/classification_modernbert_unsloth.ipynb`  
**Objectif** : Classification multi-classe (12 labels) de réclamations consommateurs financières.

---

## 1. Données d'entraînement

| Paramètre | Valeur |
| --- | --- |
| Source | `/home/will/Work/formation-OC/P12/training_cls/data/raw/dataset.csv` |
| Lignes nettoyées | 367,123 |
| Labels | 12 |
| Train sample | 5,000 |
| Eval sample | 500 |
| Test size | 0.2 |
| Seed | 3407 |

### Distribution des labels (train)

| Label | Count | % |
| --- | ---: | ---: |
| Credit card | 501 | 10.0% |
| Consumer Loan | 493 | 9.9% |
| Vehicle loan or lease | 491 | 9.8% |
| Payday loan | 489 | 9.8% |
| Money transfer | 489 | 9.8% |
| Debt collection | 478 | 9.6% |
| Credit reporting | 476 | 9.5% |
| Student loan | 471 | 9.4% |
| Mortgage | 467 | 9.3% |
| Bank account | 467 | 9.3% |
| Other financial service | 171 | 3.4% |
| Virtual currency | 7 | 0.1% |

### Poids de classe

| Label | Weight |
| --- | ---: |
| Bank account | 0.892 |
| Consumer Loan | 0.845 |
| Credit card | 0.832 |
| Credit reporting | 0.875 |
| Debt collection | 0.872 |
| Money transfer | 0.852 |
| Mortgage | 0.892 |
| Other financial service | 2.437 |
| Payday loan | 0.852 |
| Student loan | 0.885 |
| Vehicle loan or lease | 0.849 |
| Virtual currency | 59.524 |

---

## 2. Configuration

| Paramètre | Valeur |
| --- | --- |
| Modèle | `unsloth/ModernBERT-large` |
| max_seq_length | 1024 |
| num_labels | 12 |
| Approche | Full finetuning |
| batch_size | 16 |
| gradient_accumulation | 8 |
| num_epochs | 8 |
| learning_rate | 3e-05 |
| warmup_steps | 50 |
| optim | adamw_torch |
| weight_decay | 0.01 |
| lr_scheduler | linear |
| Loss | CrossEntropyLoss (class-weighted) |

---

## 3. Training Loop

| Métrique | Valeur |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5080 |
| VRAM max | 15.46 GB |
| VRAM pic réservée | 4.561 GB (29.5%) |
| Delta entraînement | 3.797 GB |
| Durée | 2109.7s (35.2 min) |
| Samples/s | 18.96 |
| Steps/s | 0.15 |
| **Train loss** | **1.6382** |
| Epochs | 8.0 |

---

## 4. Évaluation

| Métrique | Valeur |
| --- | --- |
| **Accuracy** | **64.8%** (324/500) |
| **F1 macro** | **0.4525** |

### Classification report

```
                         precision    recall  f1-score   support

           Bank account       0.74      0.63      0.68        41
          Consumer Loan       0.12      0.14      0.13        14
            Credit card       0.58      0.58      0.58        52
       Credit reporting       0.78      0.64      0.70       158
        Debt collection       0.73      0.62      0.67       114
         Money transfer       0.47      1.00      0.64         8
               Mortgage       0.86      0.83      0.85        72
Other financial service       0.00      0.00      0.00         2
            Payday loan       0.12      0.30      0.17        10
           Student loan       0.71      0.87      0.78        23
  Vehicle loan or lease       0.14      0.50      0.22         6
       Virtual currency       0.00      0.00      0.00         0

               accuracy                           0.65       500
              macro avg       0.44      0.51      0.45       500
           weighted avg       0.71      0.65      0.67       500
```

### Accuracy par classe

| Label | Correct / Total | Accuracy |
| --- | --- | ---: |
| Money transfer | 8 / 8 | 100.0% |
| Student loan | 20 / 23 | 87.0% |
| Mortgage | 60 / 72 | 83.3% |
| Credit reporting | 101 / 158 | 63.9% |
| Bank account | 26 / 41 | 63.4% |
| Debt collection | 71 / 114 | 62.3% |
| Credit card | 30 / 52 | 57.7% |
| Vehicle loan or lease | 3 / 6 | 50.0% |
| Payday loan | 3 / 10 | 30.0% |
| Consumer Loan | 2 / 14 | 14.3% |
| Other financial service | 0 / 2 | 0.0% |
| Virtual currency | 0 / 0 | 0.0% |

### Matrice de confusion

|                               |   pred: Bank account |   pred: Consumer Loan |   pred: Credit card |   pred: Credit reporting |   pred: Debt collection |   pred: Money transfer |   pred: Mortgage |   pred: Other financial service |   pred: Payday loan |   pred: Student loan |   pred: Vehicle loan or lease |   pred: Virtual currency |
|:------------------------------|---------------------:|----------------------:|--------------------:|-------------------------:|------------------------:|-----------------------:|-----------------:|--------------------------------:|--------------------:|---------------------:|------------------------------:|-------------------------:|
| true: Bank account            |                   26 |                     0 |                   4 |                        1 |                       1 |                      3 |                0 |                               2 |                   3 |                    0 |                             1 |                        0 |
| true: Consumer Loan           |                    1 |                     2 |                   0 |                        3 |                       1 |                      1 |                1 |                               0 |                   3 |                    0 |                             2 |                        0 |
| true: Credit card             |                    5 |                     0 |                  30 |                        7 |                       5 |                      0 |                1 |                               0 |                   2 |                    0 |                             2 |                        0 |
| true: Credit reporting        |                    1 |                     6 |                  13 |                      101 |                      14 |                      1 |                3 |                               2 |                   3 |                    4 |                            10 |                        0 |
| true: Debt collection         |                    0 |                     4 |                   5 |                       13 |                      71 |                      2 |                4 |                               3 |                   5 |                    3 |                             3 |                        1 |
| true: Money transfer          |                    0 |                     0 |                   0 |                        0 |                       0 |                      8 |                0 |                               0 |                   0 |                    0 |                             0 |                        0 |
| true: Mortgage                |                    2 |                     1 |                   0 |                        3 |                       1 |                      0 |               60 |                               0 |                   4 |                    1 |                             0 |                        0 |
| true: Other financial service |                    0 |                     0 |                   0 |                        0 |                       1 |                      1 |                0 |                               0 |                   0 |                    0 |                             0 |                        0 |
| true: Payday loan             |                    0 |                     2 |                   0 |                        1 |                       3 |                      0 |                0 |                               1 |                   3 |                    0 |                             0 |                        0 |
| true: Student loan            |                    0 |                     1 |                   0 |                        0 |                       0 |                      1 |                0 |                               0 |                   1 |                   20 |                             0 |                        0 |
| true: Vehicle loan or lease   |                    0 |                     1 |                   0 |                        0 |                       0 |                      0 |                1 |                               0 |                   1 |                    0 |                             3 |                        0 |
| true: Virtual currency        |                    0 |                     0 |                   0 |                        0 |                       0 |                      0 |                0 |                               0 |                   0 |                    0 |                             0 |                        0 |

---

## 5. Conclusion

| | |
| --- | --- |
| **Verdict** | **Faible** |
| Accuracy | 64.8% |
| F1 macro | 0.4525 |
| Train loss | 1.6382 |
| Classes à recall 0% | Other financial service |
| Classes fortes (≥60%) | Money transfer, Student loan, Mortgage, Credit reporting, Bank account, Debt collection |

> Le modèle peine sur la majorité des classes. Augmenter significativement le train sample et le nombre d'epochs.
