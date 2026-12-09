# CPSI-77503-Low-Rank-Rebels-LORA
LoRA: Low-Rank Adaptation of LLM

# LoRA Reproduction on RoBERTa-base

PyTorch reproduction of **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2022) evaluating `FacebookAI/roberta-base` across GLUE benchmarks (Table 2) and rank/target-matrix ablations (Section 7).

**Author:** Ayan Huda (Team Low Rank Rebels — CPSI 77503)

---

## Key Findings

* **99.76% Parameter Reduction:** Cuts trainable encoder parameters from `124,647,170` (Full Fine-Tuning) down to `294,912` (`0.24%`) using rank $r=8$ adapters on $W_q$ and $W_v$.
* **35.9%–42.4% Peak VRAM Savings:** Eliminating AdamW optimizer states for frozen backbone weights cuts peak Tesla T4 GPU memory across every task (`2.90 GB` $\rightarrow$ `1.67 GB` on MRPC).
* **Task Parity & Regularization:** Matches Full Fine-Tuning within `0.25%` on MRPC and `1.03%` on SST-2, while outperforming Full Fine-Tuning by `+2.77` MCC points on CoLA (`61.07%` vs. `58.30%`) due to reduced overfitting.
* **Ablation Insights (Section 7):** Accuracy on MRPC peaks at rank $r=4$ (`88.97%`), and adapting both $W_q + W_v$ ($r=4$) beats adapting $W_q$ alone ($r=8$) by `+3.68%` at the exact same `147,456`-parameter budget.

---

## Repository Structure

```text
├── lora_roberta.py                  # Custom LoRALinear PyTorch implementation & training script
├── RoBERTa_LoRA_Reproduction.ipynb  # Colab/Jupyter notebook for Table 2 & Section 7 runs
├── table2_roberta_results.json      # Raw GLUE benchmark metrics, VRAM, and runtime logs
├── ablation_roberta_results.json    # Raw MRPC rank sweep (r=1,2,4,8) & Wq-only ablation logs
├── roberta_table2_comparison.png    # Accuracy and GPU VRAM comparison bar chart
└── README.md
