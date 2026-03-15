import torch
import json
import os
import zlib
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
import argparse
import random


def compute_loss(text, model, tokenizer, device, max_length=2048):
    """Compute per-token negative log-likelihood for a text."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    return outputs.loss.item()


def compute_token_losses(text, model, tokenizer, device, max_length=2048):
    """Compute per-token losses (not aggregated)."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
    token_losses = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    return token_losses.cpu().numpy()


def compute_token_logprobs(text, model, tokenizer, device, max_length=2048):
    """Compute per-token log probabilities."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    return token_log_probs[0].cpu().numpy()


def compute_wbc_score(target_token_losses, ref_token_losses,
                      window_lengths=[2, 3, 4, 6, 9, 13, 18, 25, 32, 40]):
    """
    Window-Based Comparison (WBC) score.

    For each window size, slide across token losses and cast binary votes
    based on whether target loss < reference loss in that window.
    Aggregate votes across all window sizes using sign statistics.

    Higher score = more likely member.
    """
    n_tokens = min(len(target_token_losses), len(ref_token_losses))

    if n_tokens < 2:
        return 0.0

    # Per-token difference: positive means target has lower loss (more confident)
    diff = ref_token_losses[:n_tokens] - target_token_losses[:n_tokens]

    total_votes = 0
    positive_votes = 0

    for w in window_lengths:
        if w > n_tokens:
            continue

        for start in range(n_tokens - w + 1):
            window_diff = diff[start:start + w]
            window_mean = np.mean(window_diff)

            if window_mean > 0:
                positive_votes += 1
            total_votes += 1

    if total_votes == 0:
        return 0.0

    wbc_score = positive_votes / total_votes

    return wbc_score


def main():
    parser = argparse.ArgumentParser(description="MIA Attack Suite (LR + Loss + WBC)")
    parser.add_argument("--target_model", type=str, default="UBC-SLIME/colx_531_smollm2-360m")
    parser.add_argument("--base_model", type=str, default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--dataset", type=str, default="UBC-SLIME/colx_531_group_project")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split (train=labeled dev, test=kaggle)")
    parser.add_argument("--output_path", type=str, default="./results/mia_results.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--wbc_windows", type=str, default="2,3,4,6,9,13,18,25,32,40",
                        help="Comma-separated window lengths for WBC")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    random.seed(args.seed)
    wbc_windows = [int(x) for x in args.wbc_windows.split(",")]

    # Load models
    print("Loading target model...")
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.float32
    ).to(device).eval()

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float32
    ).to(device).eval()

    # Load data
    print(f"Loading dataset {args.dataset} (split={args.split})...")
    dataset = load_dataset(args.dataset, split=args.split)
    data = list(dataset)

    if args.max_samples and args.max_samples < len(data):
        data = random.sample(data, args.max_samples)

    # Run attacks
    print(f"Running MIA attacks on {len(data)} samples...")
    print(f"  WBC window lengths: {wbc_windows}")

    results = []
    labels = []
    all_scores = {
        "likelihood_ratio": [],
        "loss_attack": [],
        "wbc": [],
    }

    for sample in tqdm(data, desc="Computing scores"):
        text = sample.get("text", "")
        label = sample.get("is_member", None)
        sample_id = sample.get("id", "")

        if not text:
            continue

        # Compute sequence-level losses
        target_loss = compute_loss(text, target_model, tokenizer, device, args.max_length)
        base_loss = compute_loss(text, base_model, tokenizer, device, args.max_length)

        # Compute token-level losses (for WBC)
        target_token_losses = compute_token_losses(text, target_model, tokenizer, device, args.max_length)
        ref_token_losses = compute_token_losses(text, base_model, tokenizer, device, args.max_length)

        # --- Scores ---
        lr_score = base_loss - target_loss
        loss_score = -target_loss

        wbc_score = compute_wbc_score(target_token_losses, ref_token_losses, wbc_windows)

        results.append({
            "id": sample_id,
            "target_loss": target_loss,
            "base_loss": base_loss,
            "lr_score": lr_score,
            "loss_score": loss_score,
            "wbc_score": wbc_score,
            "label": label
        })

        if label is not None:
            labels.append(label)
            all_scores["likelihood_ratio"].append(lr_score)
            all_scores["loss_attack"].append(loss_score)
            all_scores["wbc"].append(wbc_score)

    # Compute metrics
    metrics = {}
    if labels:
        labels_arr = np.array(labels)

        for name, scores in all_scores.items():
            scores_arr = np.array(scores)
            auc = roc_auc_score(labels_arr, scores_arr)

            fpr, tpr, _ = roc_curve(labels_arr, scores_arr)
            tpr_at_01 = tpr[np.argmin(np.abs(fpr - 0.01))]
            tpr_at_05 = tpr[np.argmin(np.abs(fpr - 0.05))]
            tpr_at_10 = tpr[np.argmin(np.abs(fpr - 0.10))]

            metrics[name] = {
                "auc": auc,
                "tpr@0.01": tpr_at_01,
                "tpr@0.05": tpr_at_05,
                "tpr@0.10": tpr_at_10
            }

            print(f"\n{name}:")
            print(f"  AUC: {auc:.4f}")
            print(f"  TPR@1%FPR: {tpr_at_01:.4f}")
            print(f"  TPR@5%FPR: {tpr_at_05:.4f}")
            print(f"  TPR@10%FPR: {tpr_at_10:.4f}")

    # Save
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    output = {
        "metrics": metrics,
        "scores": results
    }

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(args.output_path, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)


    print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()
