# CPSI-77503-Low-Rank-Rebels-LORA
LoRA: Low-Rank Adaptation of LLM poc

This repository contains code and experiments used to evaluate the findings of the paper, LoRA: Low-Rank Adaptation of Large Language Models.

### SMS Spam Classification — Shelby Aycock

- **Notebook:** `LoRA.ipynb`
- **Model:** RoBERTa-base
- **Dataset:** UCI SMS Spam Collection
- **Methodology:** Compare full fine-tuning and LoRA using the same dataset splits, batch size, and number of epochs.
- **Evaluation Metrics:** Accuracy, precision, recall, F1 score, test loss, training time, and trainable parameters.
- **Results:** LoRA achieved 99.64% accuracy while training only 0.71% of its parameters.

**To run:** Open `LoRA.ipynb` in Google Colab, enable GPU acceleration, and run all cells.
