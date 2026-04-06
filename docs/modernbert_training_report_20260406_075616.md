# ModernBERT-large — Training Report

**Date** : 2026-04-06 07:56  
**Run name** : `modernbert-cls-293698-seed3407`  
**Notebook** : `notebook/classification_modernbert_unsloth.ipynb`  
**Objectif** : Classification multi-classe (11 labels) de réclamations consommateurs financières.

---

## 1. Données d'entraînement

| Paramètre | Valeur |
| --- | --- |
| Source | `/home/will/Work/formation-OC/P12/training_cls/data/raw/dataset.csv` |
| Lignes nettoyées | 367,123 |
| Labels | 11 |
| Train sample | 293,698 |
| Eval sample | 5,000 |
| Test size | 0.2 |
| Seed | 3407 |

### Distribution des labels (train)

| Label | Count | % |
| --- | ---: | ---: |
| Credit reporting | 88234 | 30.0% |
| Debt collection | 67454 | 23.0% |
| Mortgage | 42356 | 14.4% |
| Credit card | 33198 | 11.3% |
| Bank account | 22171 | 7.5% |
| Student loan | 17425 | 5.9% |
| Consumer Loan | 7554 | 2.6% |
| Money transfer | 5562 | 1.9% |
| Payday loan | 4924 | 1.7% |
| Vehicle loan or lease | 4576 | 1.6% |
| Other financial service | 244 | 0.1% |

### Poids de classe

| Label | Weight |
| --- | ---: |
| Bank account | 1.204 |
| Consumer Loan | 3.535 |
| Credit card | 0.804 |
| Credit reporting | 0.303 |
| Debt collection | 0.396 |
| Money transfer | 4.800 |
| Mortgage | 0.630 |
| Other financial service | 109.425 |
| Payday loan | 5.422 |
| Student loan | 1.532 |
| Vehicle loan or lease | 5.835 |

---

## 2. Configuration

| Paramètre | Valeur |
| --- | --- |
| Modèle | `unsloth/ModernBERT-large` |
| max_seq_length | 1024 |
| num_labels | 11 |
| Approche | Full finetuning |
| batch_size | 16 |
| gradient_accumulation | 4 |
| num_epochs | 2 |
| learning_rate | 2e-05 |
| warmup_steps | 200 |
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
| VRAM pic réservée | 4.578 GB (29.6%) |
| Delta entraînement | 3.814 GB |
| Durée | 22800.1s (380.0 min) |
| Samples/s | 25.76 |
| Steps/s | 0.40 |
| **Train loss** | **0.9178** |
| Epochs | 1.600098055237784 |

---

## 4. Évaluation

| Métrique | Valeur |
| --- | --- |
| **Accuracy** | **78.2%** (3909/5000) |
| **F1 macro** | **0.6126** |

### Classification report

```
                         precision    recall  f1-score   support

           Bank account       0.73      0.79      0.76       392
          Consumer Loan       0.29      0.39      0.33       122
            Credit card       0.75      0.78      0.76       602
       Credit reporting       0.89      0.76      0.82      1509
        Debt collection       0.82      0.77      0.79      1119
         Money transfer       0.65      0.78      0.71        95
               Mortgage       0.90      0.91      0.90       726
Other financial service       0.00      0.00      0.00         4
            Payday loan       0.36      0.62      0.46        80
           Student loan       0.74      0.93      0.83       277
  Vehicle loan or lease       0.29      0.50      0.37        74

               accuracy                           0.78      5000
              macro avg       0.58      0.66      0.61      5000
           weighted avg       0.80      0.78      0.79      5000
```

### Accuracy par classe

| Label | Correct / Total | Accuracy |
| --- | --- | ---: |
| Student loan | 257 / 277 | 92.8% |
| Mortgage | 660 / 726 | 90.9% |
| Bank account | 310 / 392 | 79.1% |
| Credit card | 469 / 602 | 77.9% |
| Money transfer | 74 / 95 | 77.9% |
| Debt collection | 858 / 1119 | 76.7% |
| Credit reporting | 1146 / 1509 | 75.9% |
| Payday loan | 50 / 80 | 62.5% |
| Vehicle loan or lease | 37 / 74 | 50.0% |
| Consumer Loan | 48 / 122 | 39.3% |
| Other financial service | 0 / 4 | 0.0% |

### Matrice de confusion

|                               |   pred: Bank account |   pred: Consumer Loan |   pred: Credit card |   pred: Credit reporting |   pred: Debt collection |   pred: Money transfer |   pred: Mortgage |   pred: Other financial service |   pred: Payday loan |   pred: Student loan |   pred: Vehicle loan or lease |
|:------------------------------|---------------------:|----------------------:|--------------------:|-------------------------:|------------------------:|-----------------------:|-----------------:|--------------------------------:|--------------------:|---------------------:|------------------------------:|
| true: Bank account            |                  310 |                     4 |                  34 |                        5 |                       9 |                     20 |                7 |                               0 |                   1 |                    0 |                             2 |
| true: Consumer Loan           |                    2 |                    48 |                   6 |                        6 |                      10 |                      1 |                3 |                               0 |                  13 |                    4 |                            29 |
| true: Credit card             |                   43 |                     9 |                 469 |                       23 |                      24 |                     14 |                3 |                               0 |                   5 |                    3 |                             9 |
| true: Credit reporting        |                   22 |                    34 |                  72 |                     1146 |                     114 |                      1 |               34 |                               0 |                   6 |                   45 |                            35 |
| true: Debt collection         |                   11 |                    27 |                  33 |                       92 |                     858 |                      1 |               18 |                               0 |                  44 |                   26 |                             9 |
| true: Money transfer          |                   15 |                     0 |                   1 |                        0 |                       1 |                     74 |                1 |                               0 |                   2 |                    1 |                             0 |
| true: Mortgage                |                   11 |                    15 |                   9 |                        4 |                      10 |                      1 |              660 |                               0 |                   9 |                    6 |                             1 |
| true: Other financial service |                    2 |                     1 |                   0 |                        0 |                       1 |                      0 |                0 |                               0 |                   0 |                    0 |                             0 |
| true: Payday loan             |                    5 |                     7 |                   3 |                        4 |                       1 |                      2 |                3 |                               0 |                  50 |                    2 |                             3 |
| true: Student loan            |                    1 |                     0 |                   2 |                        1 |                       5 |                      0 |                4 |                               0 |                   5 |                  257 |                             2 |
| true: Vehicle loan or lease   |                    1 |                    20 |                   0 |                        3 |                       7 |                      0 |                2 |                               0 |                   2 |                    2 |                            37 |

---

## 5. Conclusion

| | |
| --- | --- |
| **Verdict** | **Moyen** |
| Accuracy | 78.2% |
| F1 macro | 0.6126 |
| Train loss | 0.9178 |
| Classes à recall 0% | Other financial service |
| Classes fortes (≥60%) | Student loan, Mortgage, Bank account, Credit card, Money transfer, Debt collection, Credit reporting, Payday loan |

> Performances acceptables mais insuffisantes en production. Augmenter les données et/ou le nombre d'epochs.
