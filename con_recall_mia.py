#!/usr/bin/env python3
"""
CON-RECALL: Contrastive Decoding MIA (3-pass)

Method: Compare log-likelihoods conditioned on member vs non-member prefixes.
Passes per sample: 3 (unconditional + member-prefix + non-member-prefix)
"""

# ── Setup ──

import argparse
import gc
import json
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve


def parse_args():
    p = argparse.ArgumentParser(
        description="CON-RECALL: Contrastive Decoding MIA (3-pass)",
    )
    # ── Config ──
    p.add_argument("--target_model", type=str,
                    default="UBC-SLIME/colx_531_smollm2-360m")
    p.add_argument("--dataset", type=str,
                    default="UBC-SLIME/colx_531_group_project")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--gamma", type=float, default=3.0,
                    help="contrastive strength, try 0.5, 1.0, 1.5")
    p.add_argument("--n_prefixes", type=int, default=1,
                    help="1 = fastest (3 passes), increase for stability")
    p.add_argument("--output_dir", type=str, default="./results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_dev", action="store_true")
    p.add_argument("--skip_test", action="store_true")
    p.add_argument("--gamma_sweep", action="store_true")
    p.add_argument("--use_negative", action="store_true",
                    help="Use NEGATIVE scores for submission")
    return p.parse_args()


# ── Core Functions ──

def compute_log_likelihood(text, model, tokenizer, device, max_length):
    """Compute average per-token log-likelihood (no prefix)."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(device)
    if input_ids.shape[1] < 2:
        return 0.0
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    return -outputs.loss.item()


def compute_prefixed_log_likelihood(prefix, text, model, tokenizer, device, max_length):
    """Compute log-likelihood of TEXT ONLY, with prefix prepended."""
    prefix_ids = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=128).input_ids
    text_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).input_ids

    # Remove duplicate BOS token
    if text_ids[0, 0] == tokenizer.bos_token_id and prefix_ids[0, 0] == tokenizer.bos_token_id:
        text_ids = text_ids[:, 1:]

    combined_ids = torch.cat([prefix_ids, text_ids], dim=1)[:, :max_length].to(device)
    prefix_len = prefix_ids.shape[1]

    if combined_ids.shape[1] < prefix_len + 2:
        return 0.0

    with torch.no_grad():
        outputs = model(combined_ids)
        logits = outputs.logits

    # Loss ONLY on text portion
    text_start = prefix_len - 1
    text_end = combined_ids.shape[1] - 1
    if text_start >= text_end:
        return 0.0

    shift_logits = logits[:, text_start:text_end, :]
    shift_labels = combined_ids[:, prefix_len:text_end + 1]

    min_len = min(shift_logits.shape[1], shift_labels.shape[1])
    shift_logits = shift_logits[:, :min_len, :]
    shift_labels = shift_labels[:, :min_len]

    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')
    loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    return -loss.item()


def con_recall_score(text, model, tokenizer, device, prefix_members, prefix_non_members, gamma, max_length):
    """Compute CON-RECALL score for a single text."""
    ll_uncond = compute_log_likelihood(text, model, tokenizer, device, max_length)

    ll_mem_list = []
    ll_non_list = []
    for i in range(len(prefix_members)):
        ll_mem_list.append(compute_prefixed_log_likelihood(prefix_members[i]["text"], text, model, tokenizer, device, max_length))
        ll_non_list.append(compute_prefixed_log_likelihood(prefix_non_members[i]["text"], text, model, tokenizer, device, max_length))

    ll_mem = np.mean(ll_mem_list)
    ll_non = np.mean(ll_non_list)

    if abs(ll_uncond) < 1e-8:
        return 0.0, ll_uncond, ll_mem, ll_non

    score = (ll_non - gamma * ll_mem) / abs(ll_uncond)
    return score, ll_uncond, ll_mem, ll_non


def select_prefixes(train_data, n_prefixes):
    # Pick member & non-member prefixes from train set
    members = [s for s in train_data if s.get("is_member") == 1]
    non_members = [s for s in train_data if s.get("is_member") == 0]

    # Sort by length, pick medium-short texts as prefixes (save tokens)
    members_sorted = sorted(members, key=lambda x: len(x["text"].split()))
    non_members_sorted = sorted(non_members, key=lambda x: len(x["text"].split()))

    mid = len(members_sorted) // 4
    prefix_members = random.sample(members_sorted[mid:mid*2], n_prefixes)
    prefix_non_members = random.sample(non_members_sorted[mid:mid*2], n_prefixes)

    for i in range(n_prefixes):
        print(f"Member prefix {i}: {len(prefix_members[i]['text'].split())} words")
        print(f"Non-mem prefix {i}: {len(prefix_non_members[i]['text'].split())} words")

    return prefix_members, prefix_non_members


def run_con_recall(data, split_name, model, tokenizer, device, prefix_members, prefix_non_members, gamma, max_length):
    """Run CON-RECALL on a dataset split."""
    results = []
    for idx, sample in enumerate(tqdm(data, desc=f"CON-RECALL ({split_name})")):
        text = sample.get("text", "")
        sample_id = sample.get("id", "")
        label = sample.get("is_member", None)

        if not text:
            results.append({"id": sample_id, "score": 0.0, "label": label})
            continue

        score, ll_uncond, ll_mem, ll_non = con_recall_score(
            text, model, tokenizer, device,
            prefix_members, prefix_non_members, gamma, max_length,
        )

        results.append({
            "id": sample_id,
            "score": float(score),
            "ll_uncond": float(ll_uncond),
            "ll_mem": float(ll_mem),
            "ll_non": float(ll_non),
            "label": label,
        })

        # Periodic GPU cleanup
        if (idx + 1) % 500 == 0:
            torch.cuda.empty_cache()

    return results


def main():
    args = parse_args()

    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model (only ONE model needed)
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.float16
    ).to(DEVICE).eval()
    print("Model loaded!")

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(args.dataset)
    train_data = list(dataset["train"])
    dev_data = list(dataset["validation"])
    test_data = list(dataset["test"])
    print(f"Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")

    prefix_members, prefix_non_members = select_prefixes(train_data, args.n_prefixes)

    USE_NEGATIVE = args.use_negative

    # ── Run on Dev Set (Evaluation) ──
    if not args.skip_dev:
        dev_results = run_con_recall(
            dev_data, "dev", model, tokenizer, DEVICE,
            prefix_members, prefix_non_members, args.gamma, args.max_length,
        )

        # ── Evaluate ──
        labels = np.array([r["label"] for r in dev_results])
        scores = np.array([r["score"] for r in dev_results])

        auc = roc_auc_score(labels, scores)
        fpr, tpr, _ = roc_curve(labels, scores)
        tpr_at_fpr01 = tpr[np.searchsorted(fpr, 0.1, side="right") - 1]

        print(f"{'='*50}")
        print(f"CON-RECALL Dev Results")
        print(f"  AUC:          {auc:.4f}")
        print(f"  TPR@FPR=0.1:  {tpr_at_fpr01:.4f}")
        print(f"  gamma:        {args.gamma}")
        print(f"{'='*50}")

        # Check if score direction is flipped
        auc_flip = roc_auc_score(labels, -scores)
        if auc_flip > auc:
            print(f"\n⚠️ Flipped AUC is higher: {auc_flip:.4f}")
            print("Use NEGATIVE scores for submission!")
            USE_NEGATIVE = True

        # Save dev results
        with open(os.path.join(args.output_dir, "con_recall_dev.json"), "w") as f:
            json.dump({"gamma": args.gamma, "auc": auc, "results": dev_results}, f, indent=2)
        print("Dev results saved.")

        # Quick gamma sweep using cached dev scores (no extra GPU needed!)
        # Just re-compute the score formula with different gamma
        if args.gamma_sweep:
            for gamma in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
                recomputed = []
                for r in dev_results:
                    ll_uncond = r["ll_uncond"]
                    ll_mem = r["ll_mem"]
                    ll_non = r["ll_non"]
                    if abs(ll_uncond) < 1e-8:
                        recomputed.append(0.0)
                    else:
                        recomputed.append((ll_non - gamma * ll_mem) / abs(ll_uncond))
                recomputed = np.array(recomputed)
                auc_pos = roc_auc_score(labels, recomputed)
                auc_neg = roc_auc_score(labels, -recomputed)
                best = max(auc_pos, auc_neg)
                print(f"gamma={gamma:.1f}  AUC={best:.4f} {'(flipped)' if auc_neg > auc_pos else ''}")

    # ── Run on Test Set & Generate Submission ──
    if not args.skip_test:
        # ── Run on test set ──
        test_results = run_con_recall(
            test_data, "test", model, tokenizer, DEVICE,
            prefix_members, prefix_non_members, args.gamma, args.max_length,
        )

        # ── Generate Kaggle submission CSV ──
        csv_path = os.path.join(args.output_dir, "con_recall_submission.csv")

        with open(csv_path, "w") as f:
            f.write("id,score\n")
            for r in test_results:
                s = -r["score"] if USE_NEGATIVE else r["score"]
                f.write(f"{r['id']},{s}\n")

        print(f"Kaggle submission saved to {csv_path}")
        print(f"Score direction: {'NEGATIVE' if USE_NEGATIVE else 'POSITIVE'}")

        # Save test results
        with open(os.path.join(args.output_dir, "con_recall_test.json"), "w") as f:
            json.dump({"gamma": args.gamma, "results": test_results}, f, indent=2)
        print("Test results saved.")

    # Free GPU memory
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print("GPU memory freed.")


if __name__ == "__main__":
    main()
