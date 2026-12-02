# Context Over Keywords: Custom vs. Pretrained Networks for News Classification

Ten-way classification of **134,637 HuffPost articles** from the headline and short description, comparing a linear baseline, two custom recurrent networks, and DistilBERT transfer learning.

📄 [Technical report](report/technical_report.pdf)

## Results (full 13,464-article validation set)

| Model | Accuracy | Macro F1 | Trainable params | Train time |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 79.98% | 0.7710 | 100K | 15 s |
| BiLSTM | 81.16% | 0.7879 | 2.67M | 31 min |
| **CNN-BiLSTM (selected)** | **81.92%** | **0.7928** | 2.66M | **20 min** |

**Locked final model on the untouched test set: 81.65% accuracy, 0.7840 macro F1.** That is within 0.3 points of validation, so the model did not overfit to model selection.

- **The CNN front end paid off in speed, not just accuracy.** Convolution and pooling halve the sequence length the LSTM processes, cutting per-step time from about 437 ms to 253 ms (38% faster overall).
- **DistilBERT (frozen and partially fine-tuned) reached only 0.670 macro F1**, but it was trained on 1,500 examples on CPU. On a shared 400-article subset the CNN-BiLSTM still led (0.822 macro F1). The lesson: an efficient architecture trained on all the data beat a larger pretrained model trained on a sliver.
- **Errors cluster where the categories overlap editorially.** BUSINESS had the lowest recall (0.479); of its 309 misses, 125 went to POLITICS and 75 to WELLNESS. The most frequent single error was WORLD NEWS → POLITICS (149 articles). WELLNESS ↔ PARENTS (128 + 91) looks more like label ambiguity than model error.

## Approach

- **Data:** the HuffPost News Category Dataset (Misra, 2018) via a Hugging Face mirror. Overlapping labels were consolidated, the 10 largest categories kept, and the data split 80/10/10 stratified. Macro F1 was the primary metric because classes are imbalanced (POLITICS is 24%, BUSINESS 4%).
- **Custom models:** Keras tokenizer (20K vocabulary, 100 tokens), 128-d trainable embedding, BiLSTM (64 units per direction) with spatial, recurrent, and dense dropout. The improved model adds a Conv1D (64 filters, width 3) and max pooling before the BiLSTM, with nothing else changed. Both use early stopping with best weights restored.
- **Transfer learning:** DistilBERT with a frozen backbone (head only, 598K params) vs. fine-tuning the last transformer block (7.7M params), using AdamW, gradient clipping, and a 50× smaller learning rate for the unfrozen block.
- **Discipline:** every decision was made on validation data, and the test set was evaluated exactly once at the end.

## Notebooks

1. [Data exploration and baselines](notebooks/01_eda_and_baselines.ipynb): label consolidation, class balance, text-length analysis, TF-IDF baseline, first neural baseline
2. [Custom and pretrained models](notebooks/02_custom_and_pretrained_models.ipynb): BiLSTM vs. CNN-BiLSTM experiments, DistilBERT, final model lock, test evaluation, error analysis

## What I'd do next

Fine-tune DistilBERT on the full training split with a GPU for a fair comparison, and add class-weighted loss to lift recall on BUSINESS and WORLD NEWS.

---
<sub>Final project for Advanced Machine Learning & AI (DX703), M.S. in Data Science and Artificial Intelligence, Boston University, Fall 2026.</sub>
