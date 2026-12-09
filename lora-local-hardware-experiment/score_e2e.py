"""
Score E2E predictions against MULTIPLE references per input (no Java needed).

Usage:
    pip install sacrebleu nltk pycocoevalcap
    python score_e2e.py --predictions out_small/predictions.txt --references out_small/references.txt

predictions.txt: one generated sentence per line.
references.txt : the reference sentences for input 1, a blank line, the references for input 2, a blank line, ...

These numbers approximate the official E2E scores (BLEU and NIST come from different implementations,
METEOR from NLTK instead of the Java tool), so expect small differences from the paper's table.
Say which tools you used on your slide.
"""
import argparse
import json
import re
import sys

PAPER_LORA = {"BLEU": 70.4, "NIST": 8.85, "METEOR": 46.8, "ROUGE-L": 71.8, "CIDEr": 2.53}


def load(pred_path, ref_path):
    with open(pred_path, encoding="utf-8") as f:
        preds = [line.strip() for line in f if line.strip()]
    with open(ref_path, encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")
    refs = [[l.strip() for l in b.split("\n") if l.strip()] for b in blocks if b.strip()]
    if len(preds) != len(refs):
        sys.exit(f"Error: {len(preds)} predictions but {len(refs)} groups of references. "
                 "Each blank-line-separated group in the references file must match one line in the predictions file.")
    return preds, refs


def tok(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def bleu(preds, refs):
    import sacrebleu
    width = max(len(r) for r in refs)
    streams = [[r[i] if i < len(r) else r[0] for r in refs] for i in range(width)]  # repeating a reference changes nothing
    return sacrebleu.corpus_bleu(preds, streams, lowercase=True).score


def nist(preds, refs):
    from nltk.translate.nist_score import corpus_nist
    return corpus_nist([[tok(x) for x in r] for r in refs], [tok(p) for p in preds], n=5)


def meteor(preds, refs):
    import nltk
    from nltk.translate.meteor_score import meteor_score
    for pkg in ("wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    scores = [meteor_score([tok(x) for x in r], tok(p)) for p, r in zip(preds, refs)]
    return 100 * sum(scores) / len(scores)


def coco_metrics(preds, refs):
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    gts = {i: [" ".join(tok(x)) for x in r] for i, r in enumerate(refs)}
    res = {i: [" ".join(tok(p))] for i, p in enumerate(preds)}
    rouge, _ = Rouge().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    return 100 * rouge, cider


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--out", default="scores.json")
    args = ap.parse_args()
    preds, refs = load(args.predictions, args.references)
    print(f"{len(preds)} inputs, {sum(len(r) for r in refs)} reference sentences")

    scores = {}
    for name, fn in (("BLEU", lambda: bleu(preds, refs)), ("NIST", lambda: nist(preds, refs)), ("METEOR", lambda: meteor(preds, refs))):
        try:
            scores[name] = fn()
        except Exception as e:
            print(f"Could not compute {name}: {e!r}")
    try:
        scores["ROUGE-L"], scores["CIDEr"] = coco_metrics(preds, refs)
    except Exception as e:
        print(f"Could not compute ROUGE-L and CIDEr: {e!r}")

    print(f"\n{'Metric':<10}{'Ours':>10}{'Paper LoRA':>14}{'Ours - paper':>15}")
    for name in ("BLEU", "NIST", "METEOR", "ROUGE-L", "CIDEr"):
        if name in scores:
            print(f"{name:<10}{scores[name]:>10.2f}{PAPER_LORA[name]:>14.2f}{scores[name] - PAPER_LORA[name]:>15.2f}")
        else:
            print(f"{name:<10}{'n/a':>10}{PAPER_LORA[name]:>14.2f}")
    with open(args.out, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
