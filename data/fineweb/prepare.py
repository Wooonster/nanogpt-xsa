"""
Prepare a token-budgeted FineWeb subset for nanoGPT/XSA training.

Default behavior:
- stream from FineWeb sample-10BT
- stop after roughly 3B GPT-2 tokens
- write outputs under data/fineweb/

Example:
python data/fineweb/prepare.py
python data/fineweb/prepare.py --target-tokens 1000000000
"""

import argparse
import os
import pickle
import random

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    parser.add_argument("--subset", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", default=os.path.dirname(__file__))
    parser.add_argument("--cache-dir", default=os.path.join(os.path.dirname(__file__), "cache"))
    parser.add_argument("--target-tokens", type=int, default=3_000_000_000)
    parser.add_argument("--val-frac", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=2357)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--no-streaming", dest="streaming", action="store_false")
    parser.add_argument("--progress-every", type=int, default=50_000_000)
    return parser.parse_args()


def write_tokens(file_obj, ids):
    np.asarray(ids, dtype=np.uint16).tofile(file_obj)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    dataset = load_dataset(
        args.dataset,
        args.subset,
        split=args.split,
        streaming=args.streaming,
        cache_dir=args.cache_dir,
        num_proc=None if args.streaming else args.num_proc,
    )

    rng = random.Random(args.seed)
    train_path = os.path.join(args.output_dir, "train.bin")
    val_path = os.path.join(args.output_dir, "val.bin")
    train_docs = 0
    val_docs = 0
    train_tokens = 0
    val_tokens = 0
    total_tokens = 0
    next_progress_mark = args.progress_every

    progress = tqdm(total=args.target_tokens, desc="tokenizing fineweb", unit="tok")
    with open(train_path, "wb") as train_f, open(val_path, "wb") as val_f:
        for example in dataset:
            text = example.get(args.text_column)
            if not text:
                continue
            ids = enc.encode_ordinary(text)
            ids.append(enc.eot_token)
            doc_len = len(ids)

            if total_tokens + doc_len > args.target_tokens:
                remaining = args.target_tokens - total_tokens
                if remaining <= 1:
                    break
                ids = ids[:remaining]
                doc_len = len(ids)

            if rng.random() < args.val_frac:
                write_tokens(val_f, ids)
                val_docs += 1
                val_tokens += doc_len
            else:
                write_tokens(train_f, ids)
                train_docs += 1
                train_tokens += doc_len

            total_tokens += doc_len
            progress.update(doc_len)

            if total_tokens >= next_progress_mark:
                progress.set_postfix(
                    train_tokens=f"{train_tokens/1e9:.2f}B",
                    val_tokens=f"{val_tokens/1e6:.2f}M",
                )
                next_progress_mark += args.progress_every

            if total_tokens >= args.target_tokens:
                break
    progress.close()

    meta = {
        "vocab_size": enc.n_vocab,
        "tokenizer": "gpt2",
        "dataset": args.dataset,
        "subset": args.subset,
        "split": args.split,
        "streaming": args.streaming,
        "cache_dir": args.cache_dir,
        "target_tokens": args.target_tokens,
        "actual_total_tokens": total_tokens,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_docs": train_docs,
        "val_docs": val_docs,
        "val_frac": args.val_frac,
        "seed": args.seed,
    }
    with open(os.path.join(args.output_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print("done")
    print(f"train_docs={train_docs:,}, val_docs={val_docs:,}")
    print(f"train_tokens={train_tokens:,}, val_tokens={val_tokens:,}, total_tokens={total_tokens:,}")
    print(f"wrote {train_path}")
    print(f"wrote {val_path}")


if __name__ == "__main__":
    main()
