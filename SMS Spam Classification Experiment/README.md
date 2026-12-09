# CPSI 77503 — Low Rank Rebels

This repository contains code and experiments used to evaluate findings from
[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).

## SMS Spam Classification — Shelby Aycock

I compared full fine-tuning with LoRA to see whether RoBERTa-base could identify
spam messages with similar accuracy while training fewer parameters.

- **Notebook:** `LoRA.ipynb`
- **Dataset:** [UCI SMS Spam Collection](https://huggingface.co/datasets/ucirvine/sms_spam), containing 5,574 labeled messages.
- **Data preparation:** I used the same 80% training, 10% validation, and 10% test split for both methods and tokenized messages to a maximum length of 128 tokens.
- **Training:** Both methods used two epochs and a batch size of 8. Full fine-tuning updated all model parameters with a learning rate of 0.00002. For LoRA, I froze the pretrained weights and applied adapters to the query and value projections using rank 8, alpha 16, dropout 0.05, and a learning rate of 0.0005.
- **Evaluation:** I compared accuracy, precision, recall, F1 score, test loss, training time, and the percentage of trainable parameters.

### Results

| Method | Test accuracy | Trainable parameters |
|---|---:|---:|
| Full fine-tuning | 99.46% | 100% |
| LoRA | 99.64% | 0.71% |

On the 558-message test set, LoRA classified one more message correctly while
training less than 1% of the model’s parameters.

### How to run

Open `LoRA.ipynb` in Google Colab, enable a GPU runtime, and run all cells in order.
