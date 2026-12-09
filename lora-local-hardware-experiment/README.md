# LoRA on GPT-2 Medium (E2E NLG Challenge) on a Mac

Reproduces the GPT-2 Medium experiment from Hu et al., 2021 (LoRA, Table 3) on an Apple Silicon Mac
(tested design target: M1, 16 GB). The scripts were written for this project and have not been
verified end to end, so treat the first run as a test.

## Files

| File | What it does |
|---|---|
| `setup.sh` | Creates a virtual environment (`lora-env`) and installs torch, transformers, datasets, peft, accelerate |
| `train_lora_e2e.py` | Loads E2E, adds LoRA to GPT-2 Medium, trains, generates with beam search, writes outputs |
| `scores_e2e.py` | It takes the sentences your GPT-2 script generated (predictions.txt) and compares them with the reference sentences (references.txt). It prints BLEU, NIST, METEOR, ROUGE-L and CIDEr next to the paper's LoRA numbers  |
| `results.zip` | My experimental results in zip format |

## 1. Set up (once)

```bash
bash setup.sh
source lora-env/bin/activate
```

`setup.sh` ends by printing `MPS available: True` if PyTorch can use the Apple GPU.

## 2. Quick test (do this first)

```bash
python train_lora_e2e.py --train_n 1000 --epochs 1 --test_n 20
```

It prints seconds per step and an estimate of hours left. Multiply seconds per step by 26,250 (the steps in
the full run at batch size 8) to estimate the full run.

## 3. Full run (paper settings)

```bash
caffeinate -i python train_lora_e2e.py --test_n 0
```

`caffeinate -i` stops the Mac sleeping. `--test_n 0` generates for every unique test input (about 630, which together have about 4,700 reference
sentences). The paper scored the full test set, so use 0 for your final numbers. Beam search with beam size 10 is slow,
so the default is 200 for quick checks.

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 5 | Training epochs |
| `--batch_size` | 8 | Batch size (use 4 with `--grad_accum 2` if memory is tight) |
| `--grad_accum` | 1 | Gradient accumulation steps |
| `--lr` | 2e-4 | Learning rate |
| `--train_n` | 0 | Number of training examples (0 = all, about 42,000) |
| `--test_n` | 200 | Unique test inputs to generate for (0 = all, about 630) |
| `--generate_from` | none | A saved adapter such as `out_e2e/epoch3`; skips training and only generates |
| `--max_len` | 128 | Maximum tokens per example |
| `--out` | `out_e2e` | Output folder |
| `--seed` | 42 | Random seed |

Fixed to the paper's settings: AdamW, weight decay 0.01, 500 warm-up steps (fewer for short runs),
linear decay, label smoothing 0.1, dropout 0.1, LoRA rank 4 and alpha 32, beam size 10,
length penalty 0.9, no repeated 4-grams.

### Reading the progress lines

Each line shows the speed over the last 50 steps, the average speed, and the hours left at the current speed. The
estimate covers training only; generation comes afterwards. A high estimate in the first lines is normal, because
the first steps include one-time warm-up, so wait for about step 200 before trusting it. If the estimate keeps
climbing, the Mac is slowing down: check Activity Monitor for memory pressure (yellow or red means swapping),
close other apps, keep it plugged in, and give it airflow (a fanless MacBook Air throttles when hot).

### Stopping early

An adapter is saved after every epoch. To use one, run
`python train_lora_e2e.py --generate_from out_e2e/epoch3 --test_n 0`. The learning rate would not have
decayed to zero by then, so say on your slides that you stopped early.

## 4. Outputs (in `out_e2e/`)

- `epoch1/ ... epoch5/`: the LoRA adapter after each epoch (a few MB each)
- `predictions.txt`: one generated sentence per line
- `references.txt`: reference sentences, with a blank line between inputs
- `run_summary.json`: device, epochs, steps, seconds per step, training hours, trainable parameters, test inputs generated

## 5. Score the predictions

Use the official E2E metrics scripts (`tuetschek/e2e-metrics` on GitHub). They report BLEU, NIST, METEOR,
ROUGE-L and CIDEr. METEOR needs Java. Follow that repo's README for exact usage; the main script is
`measure_scores.py`, which takes the references file and the predictions file. Python metric libraries are
easier but give slightly different numbers, so say which you used.

## 6. Fill in the results table

| Table cell | Where it comes from |
|---|---|
| Trainable parameters, Ours | `trainable_parameters` in `run_summary.json` (expect about 393,216) |
| BLEU, NIST, METEOR, ROUGE-L, CIDEr, Ours: LoRA | The scoring tool's output |
| Ours minus paper | Your score minus the paper's LoRA score (BLEU 70.4, NIST 8.85, METEOR 46.8, ROUGE-L 71.8, CIDEr 2.53) |

Also report under the table: test inputs scored (`test_inputs_generated`; the full set is about 630), epochs, seeds, and any training
subset (`train_examples`). If you scored a subset of the test set or trained for fewer epochs, your numbers are
not directly comparable with the paper's, so say so.

## Troubleshooting

- **"Dataset scripts are no longer supported"**: the script already tries the parquet version of the dataset. If both
  routes fail, run `pip install "datasets<4.0"` and try again.
- **Out of memory**: use `--batch_size 4 --grad_accum 2`, and close other apps.
- **An operation is not supported on MPS**: the script sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, so it falls back to the CPU for that operation.
- **Too slow**: use `--train_n` for a subset, fewer `--epochs`, or a free Colab GPU for the full run.

## Differences from the paper

- GPT-2 stores query, key and value in one layer (`c_attn`), so LoRA here adapts all three with one shared A matrix.
  The paper adapts query and value only. The trainable count is about 0.39M either way (the paper reports 0.35M).
- The paper averaged 3 seeds and took the best epoch; this script runs one seed and keeps every epoch's adapter.
- Training runs in float32 on the Apple GPU, which differs from the paper's hardware.
