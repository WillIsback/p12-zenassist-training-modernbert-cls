# ModernBERT-large — Training Report

**Date** : 2026-04-06 01:02  
**Run name** : `modernbert-cls-20000-seed3407`  
**Notebook** : `notebook/classification_modernbert_unsloth.ipynb`  
**Objectif** : Classification multi-classe (12 labels) de réclamations consommateurs financières.

---

## 1. Données d'entraînement

| Paramètre | Valeur |
| --- | --- |
| Source | `/home/will/Work/formation-OC/P12/training_cls/data/raw/dataset.csv` |
| Lignes nettoyées | 367,123 |
| Labels | 12 |
| Train sample | 20,000 |
| Eval sample | 2,000 |
| Test size | 0.2 |
| Seed | 3407 |

### Distribution des labels (train)

| Label | Count | % |
| --- | ---: | ---: |
| Payday loan | 2005 | 10.0% |
| Consumer Loan | 1992 | 10.0% |
| Credit card | 1989 | 9.9% |
| Credit reporting | 1988 | 9.9% |
| Mortgage | 1980 | 9.9% |
| Student loan | 1979 | 9.9% |
| Bank account | 1975 | 9.9% |
| Vehicle loan or lease | 1970 | 9.8% |
| Money transfer | 1970 | 9.8% |
| Debt collection | 1955 | 9.8% |
| Other financial service | 188 | 0.9% |
| Virtual currency | 9 | 0.0% |

### Poids de classe

| Label | Weight |
| --- | ---: |
| Bank account | 0.844 |
| Consumer Loan | 0.837 |
| Credit card | 0.838 |
| Credit reporting | 0.838 |
| Debt collection | 0.853 |
| Money transfer | 0.846 |
| Mortgage | 0.842 |
| Other financial service | 8.865 |
| Payday loan | 0.831 |
| Student loan | 0.842 |
| Vehicle loan or lease | 0.846 |
| Virtual currency | 185.185 |

---

## 2. Configuration

| Paramètre | Valeur |
| --- | --- |
| Modèle | `unsloth/ModernBERT-large` |
| max_seq_length | 1024 |
| num_labels | 12 |
| Approche | Full finetuning |
| batch_size | 16 |
| gradient_accumulation | 4 |
| num_epochs | 4 |
| learning_rate | 3e-05 |
| warmup_steps | 100 |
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
| VRAM pic réservée | 4.539 GB (29.4%) |
| Delta entraînement | 3.775 GB |
| Durée | 4244.1s (70.7 min) |
| Samples/s | 18.85 |
| Steps/s | 0.29 |
| **Train loss** | **1.1122** |
| Epochs | 4.0 |

---

## 4. Évaluation

| Métrique | Valeur |
| --- | --- |
| **Accuracy** | **76.0%** (1521/2000) |
| **F1 macro** | **0.5654** |

### Classification report

```
                         precision    recall  f1-score   support

           Bank account       0.74      0.76      0.75       164
          Consumer Loan       0.26      0.34      0.30        47
            Credit card       0.76      0.71      0.73       225
       Credit reporting       0.88      0.76      0.81       610
        Debt collection       0.82      0.73      0.77       423
         Money transfer       0.51      0.94      0.66        31
               Mortgage       0.89      0.90      0.90       318
Other financial service       0.15      0.75      0.25         4
            Payday loan       0.27      0.57      0.37        37
           Student loan       0.76      0.82      0.79       106
  Vehicle loan or lease       0.34      0.69      0.46        35
       Virtual currency       0.00      0.00      0.00         0

               accuracy                           0.76      2000
              macro avg       0.53      0.66      0.57      2000
           weighted avg       0.80      0.76      0.77      2000
```

### Accuracy par classe

| Label | Correct / Total | Accuracy |
| --- | --- | ---: |
| Money transfer | 29 / 31 | 93.5% |
| Mortgage | 287 / 318 | 90.3% |
| Student loan | 87 / 106 | 82.1% |
| Bank account | 124 / 164 | 75.6% |
| Credit reporting | 461 / 610 | 75.6% |
| Other financial service | 3 / 4 | 75.0% |
| Debt collection | 309 / 423 | 73.0% |
| Credit card | 160 / 225 | 71.1% |
| Vehicle loan or lease | 24 / 35 | 68.6% |
| Payday loan | 21 / 37 | 56.8% |
| Consumer Loan | 16 / 47 | 34.0% |
| Virtual currency | 0 / 0 | 0.0% |

### Matrice de confusion

|                               |   pred: Bank account |   pred: Consumer Loan |   pred: Credit card |   pred: Credit reporting |   pred: Debt collection |   pred: Money transfer |   pred: Mortgage |   pred: Other financial service |   pred: Payday loan |   pred: Student loan |   pred: Vehicle loan or lease |   pred: Virtual currency |
|:------------------------------|---------------------:|----------------------:|--------------------:|-------------------------:|------------------------:|-----------------------:|-----------------:|--------------------------------:|--------------------:|---------------------:|------------------------------:|-------------------------:|
| true: Bank account            |                  124 |                     1 |                  10 |                        4 |                       1 |                     15 |                1 |                               5 |                   1 |                    0 |                             2 |                        0 |
| true: Consumer Loan           |                    0 |                    16 |                   3 |                        2 |                       5 |                      1 |                1 |                               0 |                  14 |                    0 |                             5 |                        0 |
| true: Credit card             |                   23 |                     4 |                 160 |                       16 |                       8 |                      5 |                2 |                               1 |                   4 |                    0 |                             2 |                        0 |
| true: Credit reporting        |                    7 |                    10 |                  21 |                      461 |                      45 |                      3 |               12 |                               3 |                   7 |                   17 |                            24 |                        0 |
| true: Debt collection         |                    6 |                    11 |                  13 |                       35 |                     309 |                      3 |               14 |                               1 |                  20 |                    4 |                             7 |                        0 |
| true: Money transfer          |                    0 |                     1 |                   0 |                        0 |                       0 |                     29 |                0 |                               1 |                   0 |                    0 |                             0 |                        0 |
| true: Mortgage                |                    5 |                     6 |                   0 |                        3 |                       2 |                      1 |              287 |                               0 |                   5 |                    7 |                             2 |                        0 |
| true: Other financial service |                    0 |                     0 |                   0 |                        0 |                       1 |                      0 |                0 |                               3 |                   0 |                    0 |                             0 |                        0 |
| true: Payday loan             |                    1 |                     3 |                   2 |                        0 |                       4 |                      0 |                2 |                               1 |                  21 |                    0 |                             3 |                        0 |
| true: Student loan            |                    1 |                     1 |                   2 |                        1 |                       3 |                      0 |                1 |                               5 |                   4 |                   87 |                             1 |                        0 |
| true: Vehicle loan or lease   |                    0 |                     8 |                   0 |                        1 |                       0 |                      0 |                1 |                               0 |                   1 |                    0 |                            24 |                        0 |
| true: Virtual currency        |                    0 |                     0 |                   0 |                        0 |                       0 |                      0 |                0 |                               0 |                   0 |                    0 |                             0 |                        0 |

---

## 5. Conclusion

| | |
| --- | --- |
| **Verdict** | **Moyen** |
| Accuracy | 76.0% |
| F1 macro | 0.5654 |
| Train loss | 1.1122 |
| Classes fortes (≥60%) | Money transfer, Mortgage, Student loan, Bank account, Credit reporting, Other financial service, Debt collection, Credit card, Vehicle loan or lease |

> Performances acceptables mais insuffisantes en production. Augmenter les données et/ou le nombre d'epochs.
