"""Exact inference script used for the Kaggle submission.

One greedy completion per question, at most 128 new tokens, fixed prompt
template and fixed answer parser (both in common.py). No calculators, no
sampling, no reranking.

Usage:
  python inference.py --adapter outputs/final_adapter --input test.csv --output submission.csv
  python inference.py --adapter outputs/final_adapter --input validation.csv --output val_preds.csv   # also prints accuracy
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASE_MODEL, INVALID, MAX_NEW_TOKENS, accuracy_report, detect_columns,  # noqa: E402
                    generate, load_model, parse_final)

FALLBACK_ANSWER = INVALID  # starter-kit sentinel for an unparseable completion (scored as wrong)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for frozen base model)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--no_few_shot", action="store_true")
    args = ap.parse_args()

    # deterministic numerics
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    df = pd.read_csv(args.input)
    cols = detect_columns(df)
    model, tok = load_model(args.base_model, args.adapter, dtype=getattr(torch, args.dtype))
    texts = generate(model, tok, df[cols["question"]].tolist(), batch_size=args.batch_size,
                     max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                     use_few_shot=not args.no_few_shot, progress=True)
    preds = [parse_final(t) for t in texts]

    sub = pd.DataFrame({"id": df[cols["id"]],
                        "answer": [FALLBACK_ANSWER if p is None else int(p) for p in preds]})
    sub.to_csv(args.output, index=False)
    raw_path = os.path.splitext(args.output)[0] + "_completions.jsonl"
    with open(raw_path, "w") as f:
        for i, q, t, p in zip(df[cols["id"]], df[cols["question"]], texts, preds):
            f.write(json.dumps({"id": i, "question": q, "completion": t, "parsed": p}) + "\n")
    print(f"wrote {args.output} ({len(sub)} rows) and {raw_path}")
    print(f"unparseable completions: {sum(p is None for p in preds)}")

    if cols["answer"] is not None:
        diffs = df[cols["difficulty"]].tolist() if cols["difficulty"] else None
        rep, _ = accuracy_report(preds, df[cols["answer"]].tolist(), diffs)
        print("ACCURACY:", json.dumps(rep))


if __name__ == "__main__":
    main()
