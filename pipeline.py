import argparse
import json
import os
from itertools import chain

import datasets
import torch
import transformers
from datasets import Dataset, load_dataset, load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
TOKENIZER_NAME = "gpt2"
OUTPUT_DIR = "processed"


def is_article_title(line):
    # in wikitext a new article starts with a title line like " = Valkyria Chronicles III = "
    # section titles look like " = = Gameplay = = " so they are not article titles
    stripped = line.strip()
    return stripped.startswith("= ") and stripped.endswith(" =") and not stripped.startswith("= =")


def split_into_articles(lines):
    # join the lines of each article into one text and drop the empty lines
    articles = []
    current = []
    for line in lines:
        if is_article_title(line):
            if current:
                articles.append("".join(current))
            current = [line]
        elif line.strip() != "":
            current.append(line)
    if current:
        articles.append("".join(current))
    return articles


def make_tokenize_function(tokenizer):
    def tokenize_function(examples):
        out = tokenizer(examples["text"])
        # add the end of text token after every article, so blocks show where one article ends
        out["input_ids"] = [ids + [tokenizer.eos_token_id] for ids in out["input_ids"]]
        out["attention_mask"] = [mask + [1] for mask in out["attention_mask"]]
        return out
    return tokenize_function


def make_group_function(block_size):
    def group_texts(examples):
        # chain joins all lists in one pass, sum(lists, []) copies the list again for every item
        all_ids = list(chain.from_iterable(examples["input_ids"]))
        total = (len(all_ids) // block_size) * block_size
        blocks = [all_ids[i:i + block_size] for i in range(0, total, block_size)]
        masks = [[1] * block_size for _ in blocks]
        return {"input_ids": blocks, "attention_mask": masks}
    return group_texts


def build_split(split, tokenizer, block_size):
    raw = load_dataset(DATASET_NAME, DATASET_CONFIG, split=split)
    lines = raw["text"]
    empty_lines = sum(1 for line in lines if line.strip() == "")

    articles = split_into_articles(lines)
    article_ds = Dataset.from_dict({"text": articles})

    tokenized = article_ds.map(make_tokenize_function(tokenizer), batched=True, remove_columns=["text"])
    total_tokens = sum(len(ids) for ids in tokenized["input_ids"])

    # batch_size=None groups the whole split at once, so only the last partial block is dropped
    lm_ds = tokenized.map(make_group_function(block_size), batched=True, batch_size=None)

    num_blocks = len(lm_ds)
    dropped = total_tokens - num_blocks * block_size

    stats = {
        "raw_lines": len(lines),
        "empty_lines_removed": empty_lines,
        "articles": len(articles),
        "total_tokens": total_tokens,
        "blocks": num_blocks,
        "dropped_tokens": dropped,
    }
    return lm_ds, stats


def check_blocks(lm_ds, block_size):
    # every block must have exactly block_size tokens and a full attention mask
    for row in lm_ds:
        if len(row["input_ids"]) != block_size or sum(row["attention_mask"]) != block_size:
            return False
    return True


def collate_fn(batch):
    input_ids = torch.tensor([ex["input_ids"] for ex in batch], dtype=torch.long)
    attention_mask = torch.tensor([ex["attention_mask"] for ex in batch], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": input_ids.clone()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true", help="ignore saved data and process again")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    run_dir = os.path.join(OUTPUT_DIR, f"block{args.block_size}")
    stats_path = os.path.join(run_dir, "stats.json")

    if os.path.exists(stats_path) and not args.rebuild:
        print(f"loading saved data from {run_dir}")
        with open(stats_path) as f:
            stats = json.load(f)
        splits = {s: load_from_disk(os.path.join(run_dir, s)) for s in ["train", "validation"]}
    else:
        stats = {
            "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
            "tokenizer": TOKENIZER_NAME,
            "block_size": args.block_size,
            "datasets_version": datasets.__version__,
            "transformers_version": transformers.__version__,
        }
        splits = {}
        for split in ["train", "validation"]:
            lm_ds, split_stats = build_split(split, tokenizer, args.block_size)
            lm_ds.save_to_disk(os.path.join(run_dir, split))
            splits[split] = lm_ds
            stats[split] = split_stats
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=4)
        print(f"saved processed data and stats to {run_dir}")

    for split, lm_ds in splits.items():
        s = stats[split]
        print()
        print(f"[{split}]")
        print(f"  raw lines: {s['raw_lines']}, empty lines removed: {s['empty_lines_removed']}")
        print(f"  articles: {s['articles']}, tokens: {s['total_tokens']}")
        print(f"  blocks of {args.block_size}: {s['blocks']}, dropped tokens: {s['dropped_tokens']}")
        print(f"  all blocks full length: {check_blocks(lm_ds, args.block_size)}")

    train_ds = splits["train"]
    print()
    print("first 40 tokens of the first block, decoded:")
    print(repr(tokenizer.decode(train_ds[0]["input_ids"][:40])))

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))
    print()
    print("one batch from the DataLoader:")
    for key, value in batch.items():
        print(f"  {key}: {tuple(value.shape)}")


if __name__ == "__main__":
    main()
