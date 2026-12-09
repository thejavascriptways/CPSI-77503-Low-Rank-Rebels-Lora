"""
LoRA on GPT-2 Medium for the E2E NLG Challenge (Apple Silicon friendly).

Quick test (a few minutes):
    python train_lora_e2e.py --train_n 1000 --epochs 1 --test_n 20

Full run with the paper's settings (slow on a laptop):
    caffeinate -i python train_lora_e2e.py

Settings follow Hu et al., 2021 (Table 11): AdamW, lr 2e-4, batch 8, weight decay 0.01,
dropout 0.1, 500 warm-up steps, linear schedule, label smoothing 0.1, 5 epochs, rank 4,
alpha 32, beam size 10, length penalty 0.9, no repeated 4-grams.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # fall back to CPU for unsupported ops

import argparse
import json
import math
import random
import re
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1, help="use 2 with --batch_size 4 if memory is tight")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train_n", type=int, default=0, help="0 = all training examples")
    p.add_argument("--test_n", type=int, default=200, help="number of unique test inputs to generate for; 0 = all (about 630, which have about 4,700 references)")
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--out", default="out_e2e")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--generate_from", default="", help="saved adapter folder, e.g. out_e2e/epoch3; skips training and only generates")
    return p.parse_args()


def load_e2e():
    """Newer `datasets` versions no longer run dataset scripts, so try the auto-converted
    parquet files first, then the old script route (which needs `pip install "datasets<4.0"`)."""
    attempts = [
        {"path": "tuetschek/e2e_nlg", "revision": "refs/convert/parquet"},
        {"path": "tuetschek/e2e_nlg", "trust_remote_code": True},
    ]
    for kwargs in attempts:
        try:
            ds = load_dataset(**kwargs)
            print("loaded E2E with", kwargs)
            return ds
        except Exception as e:  # try the next way
            print("could not load with", kwargs, "->", repr(e)[:200])
    raise RuntimeError('Could not load the E2E dataset. Try: pip install "datasets<4.0" and run again.')


def mr_to_text(mr):
    """'name[The Eagle], food[French]' -> 'name : The Eagle | food : French'"""
    pairs = re.findall(r"([^\[\],]+?)\[(.*?)\]", mr)
    return " | ".join(f"{k.strip()} : {v.strip()}" for k, v in pairs)


def build_example(tok, mr, ref, max_len):
    prompt_ids = tok(mr_to_text(mr) + "\n")["input_ids"]
    target_ids = tok(ref)["input_ids"] + [tok.eos_token_id]
    ids = (prompt_ids + target_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]  # loss on the sentence only
    return ids, labels


def make_collate(pad_id):
    def collate(batch):
        n = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (a, b) in enumerate(batch):
            ids[i, : len(a)] = torch.tensor(a)
            labels[i, : len(b)] = torch.tensor(b)
            mask[i, : len(a)] = 1
        return ids, labels, mask
    return collate


@torch.no_grad()
def generate(model, tok, mrs, device, batch=8):
    model.eval()
    tok.padding_side = "left"
    outputs = []
    for i in range(0, len(mrs), batch):
        prompts = [mr_to_text(m) + "\n" for m in mrs[i : i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc,
            num_beams=10,
            length_penalty=0.9,
            no_repeat_ngram_size=4,
            max_new_tokens=60,
            early_stopping=True,
            pad_token_id=tok.eos_token_id,
        )
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        outputs += [t.strip().split("\n")[0] for t in texts]
        print(f"generated {min(i + batch, len(mrs))}/{len(mrs)}", flush=True)
    return outputs


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    tok = AutoTokenizer.from_pretrained("gpt2-medium")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2-medium")

    # NOTE: c_attn holds query, key and value together, so this adapts all three with one shared A matrix.
    # The trainable count is about 0.39M (same as query and value alone), but the update differs from the paper, which adapts only query and value.
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=32, lora_dropout=0.1,
                     target_modules=["c_attn"], fan_in_fan_out=True)
    if args.generate_from:
        model = PeftModel.from_pretrained(model, args.generate_from).to(device)  # generate-only mode
        args.epochs = 0
    else:
        model = get_peft_model(model, cfg).to(device)
    model.print_trainable_parameters()

    ds = load_e2e()
    train = list(zip(ds["train"]["meaning_representation"], ds["train"]["human_reference"]))
    if args.train_n:
        random.shuffle(train)
        train = train[: args.train_n]
    examples = [build_example(tok, mr, ref, args.max_len) for mr, ref in train]
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(tok.eos_token_id))

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup = min(500, max(1, total_steps // 10))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params or [torch.zeros(1, requires_grad=True)], lr=args.lr, weight_decay=0.01)  # empty in generate-only mode
    sched = get_linear_schedule_with_warmup(opt, warmup, total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
    print(f"{len(examples)} examples, {steps_per_epoch} optimizer steps per epoch, {total_steps} in total")

    start, done = time.time(), 0
    last_t, last_done = start, 0
    for epoch in range(args.epochs):
        model.train()
        for i, (ids, labels, mask) in enumerate(loader):
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
            (loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(loader):
                opt.step(); sched.step(); opt.zero_grad()
                done += 1
                if done % 50 == 0:
                    now = time.time()
                    recent = (now - last_t) / (done - last_done)  # speed over the last 50 steps
                    last_t, last_done = now, done
                    avg = (now - start) / done
                    left = (total_steps - done) * recent / 3600
                    print(f"epoch {epoch + 1} step {done}/{total_steps} loss {loss.item():.3f} "
                          f"{recent:.2f} s/step now ({avg:.2f} average), about {left:.1f} h left", flush=True)
        model.save_pretrained(f"{args.out}/epoch{epoch + 1}")  # small adapter, safe to resume from

    train_seconds = time.time() - start
    sec_per_step = train_seconds / max(done, 1)
    n_trainable = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)

    # Generate for the first N unique test inputs and write files for the E2E metrics scripts.
    refs = {}
    for mr, ref in zip(ds["test"]["meaning_representation"], ds["test"]["human_reference"]):
        refs.setdefault(mr, []).append(ref)
    all_mrs = list(refs.keys())
    mrs = all_mrs if args.test_n == 0 else all_mrs[: args.test_n]
    preds = generate(model, tok, mrs, device)
    with open(f"{args.out}/predictions.txt", "w") as f:
        f.write("\n".join(preds) + "\n")
    with open(f"{args.out}/references.txt", "w") as f:
        for mr in mrs:
            f.write("\n".join(refs[mr]) + "\n\n")  # blank line between groups of references
    summary = {
        "device": str(device), "epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "learning_rate": args.lr, "seed": args.seed, "train_examples": len(examples), "optimizer_steps": done,
        "seconds_per_step": None if args.generate_from else round(sec_per_step, 3),
        "train_hours": None if args.generate_from else round(train_seconds / 3600, 2), "generated_from": args.generate_from or None,
        "trainable_parameters": n_trainable, "test_inputs_generated": len(mrs),
    }
    with open(f"{args.out}/run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("run summary:", summary)
    print(f"wrote {args.out}/predictions.txt, {args.out}/references.txt and {args.out}/run_summary.json")
    print("Score them with the official e2e-metrics scripts (METEOR needs Java).")


if __name__ == "__main__":
    main()
