# Code and methodology review: LoRA

## Source
- Paper: Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685, ICLR 2022.
- Official code: https://github.com/microsoft/LoRA (MIT license, Microsoft). Package page: https://pypi.org/project/loralib/.
- Repository layout (from its README): `loralib/` (the package), `examples/NLG/` (GPT-2 on the E2E NLG Challenge, which the authors say reproduces the paper's result) and `examples/NLU/` (RoBERTa and DeBERTa on GLUE).
- Reviewer notes: [list the exact files you read, for example loralib/layers.py and the examples/NLG README].

## How the method works
For a frozen pretrained weight W0 (d x k), LoRA learns a low-rank update BA, with B (d x r), A (r x k) and r much smaller than d and k:
`h = W0 x + (alpha / r) B A x` (paper Equation 3, with the alpha / r scaling described in Section 4.1).
- B starts at zero, so training starts from the pretrained model; A starts random.
- Only A and B are trained. After training, BA can be added into W0, so inference has no extra latency.
- In most experiments LoRA is applied to the query and value projection matrices only.

## Key components in the official package
| Component | Role |
|---|---|
| `loralib.Linear`, `Embedding`, `Conv2d` | Drop-in replacements for `nn.Linear`, `nn.Embedding`, `nn.Conv2d` that add the low-rank pair |
| `loralib.MergedLinear` | For layers where query, key and value share one linear layer (as in GPT-2); `enable_lora=[True, False, True]` limits the update to query and value |
| `mark_only_lora_as_trainable(model)` | Freezes every parameter whose name does not contain "lora_" |
| `lora_state_dict(model)` | Saves only the small LoRA weights |
| `model.eval()` / `model.train()` | `eval()` merges BA into the weights; `train()` undoes the merge unless `merge_weights=False` |

Things I checked or would check in `loralib/layers.py` against the paper: where the scaling alpha / r is applied, how `lora_A` and `lora_B` are initialized compared with the paper's "Gaussian A, zero B", and how `MergedLinear` builds the update for the query and value slices (the maintainers explain its design in https://github.com/microsoft/LoRA/issues/69).

## Data and experimental settings reported in the paper
- GPT-2 Medium on E2E NLG Challenge (Novikova et al., 2017): about 42,000 training, 4,600 validation and 4,600 test examples; restaurant domain; slot-value inputs with several references each. AdamW, learning rate 2e-4, batch 8, 5 epochs, 500 warm-up steps, linear decay, label smoothing 0.1, dropout 0.1, LoRA rank 4 and alpha 32 on query and value; beam size 10, length penalty 0.9, no repeated 4-grams (Table 11). Mean of 3 seeds, best epoch (Appendix D.3).
- RoBERTa-base on GLUE: rank 8, alpha 8, maximum sequence length 512 (Table 9); median of 5 seeds; MRPC, RTE and STS-B start from the MNLI checkpoint (Appendix D.1).

## My study scripts (`my_study_scripts/`)
I wrote a small Hugging Face PEFT script for GPT-2 Medium on E2E (`train_lora_e2e.py`), a scorer (`score_e2e.py`) and a setup script, to study how the method is applied. They are not part of the paper's code, and no number in my report comes from them. Differences from the paper: the script adapts the combined query-key-value layer with one shared A matrix (about 0.39M trainable parameters versus the paper's 0.35M), trains in float32 on an Apple M1 GPU, and uses one seed. See `USAGE_NOTES.md` there.

## Limitations of this review
- I reviewed the documentation and code structure of the official repository; I did not run the official examples.
- The official numbers could not be re-derived here; the paper's values are used as published (see `4_Evaluation_Evidence/`).
