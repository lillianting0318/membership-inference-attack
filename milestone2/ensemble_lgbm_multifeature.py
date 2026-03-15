import torch
import json
import os
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats as scipy_stats
import argparse
import random


def compute_all_losses(text, model, tokenizer, device, max_length=2048):
    """Single forward pass: returns both sequence-level loss and per-token losses."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        seq_loss = outputs.loss.item()

        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
        token_losses = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

    return seq_loss, token_losses.cpu().numpy()


def compute_wbc_score(diff, window_lengths):
    """WBC score from pre-computed diff array."""
    n_tokens = len(diff)
    if n_tokens < 2:
        return 0.0

    total_votes = 0
    positive_votes = 0

    for w in window_lengths:
        if w > n_tokens:
            continue
        for start in range(n_tokens - w + 1):
            if np.mean(diff[start:start + w]) > 0:
                positive_votes += 1
            total_votes += 1

    if total_votes == 0:
        return 0.0
    return positive_votes / total_votes


def extract_rich_features(target_loss, base_loss, target_token_losses, ref_token_losses, text):
    """Extract 30+ features from token-level losses. No extra forward passes needed."""
    n = min(len(target_token_losses), len(ref_token_losses))
    diff = ref_token_losses[:n] - target_token_losses[:n]  # positive = target more confident
    tl = target_token_losses[:n]
    rl = ref_token_losses[:n]
    ratio = tl / (rl + 1e-8)  # per-token loss ratio

    features = {}

    # === Sequence-level (same as before) ===
    features["target_loss"] = target_loss
    features["base_loss"] = base_loss
    features["lr_score"] = base_loss - target_loss
    features["loss_score"] = -target_loss

    # === WBC with multiple window configs ===
    features["wbc_tiny"] = compute_wbc_score(diff, [2, 3, 4, 5, 6])
    features["wbc_default"] = compute_wbc_score(diff, [2, 3, 4, 6, 9, 13, 18, 25, 32, 40])
    features["wbc_large"] = compute_wbc_score(diff, [4, 8, 16, 32, 64, 128])

    # === Token loss difference statistics ===
    features["diff_mean"] = np.mean(diff)
    features["diff_var"] = np.var(diff)
    features["diff_std"] = np.std(diff)
    features["diff_max"] = np.max(diff)
    features["diff_min"] = np.min(diff)
    features["diff_median"] = np.median(diff)
    features["diff_skew"] = float(scipy_stats.skew(diff)) if n > 2 else 0.0
    features["diff_kurtosis"] = float(scipy_stats.kurtosis(diff)) if n > 3 else 0.0
    features["diff_p10"] = np.percentile(diff, 10)
    features["diff_p25"] = np.percentile(diff, 25)
    features["diff_p75"] = np.percentile(diff, 75)
    features["diff_p90"] = np.percentile(diff, 90)
    features["diff_iqr"] = features["diff_p75"] - features["diff_p25"]

    # === Fraction of tokens where target is more confident ===
    features["frac_positive_diff"] = np.mean(diff > 0)

    # === Target token loss statistics ===
    features["target_token_mean"] = np.mean(tl)
    features["target_token_var"] = np.var(tl)
    features["target_token_max"] = np.max(tl)
    features["target_token_min"] = np.min(tl)

    # === Per-token loss ratio statistics ===
    features["ratio_mean"] = np.mean(ratio)
    features["ratio_var"] = np.var(ratio)
    features["ratio_min"] = np.min(ratio)
    features["ratio_p10"] = np.percentile(ratio, 10)
    features["ratio_p25"] = np.percentile(ratio, 25)

    # === Min-K% style features (bottom 20% of target token losses) ===
    k_count = max(1, int(n * 0.2))
    sorted_tl = np.sort(tl)
    features["mink_20_mean"] = np.mean(sorted_tl[:k_count])

    # Min-K% of the diff (bottom 20% of diff values)
    sorted_diff = np.sort(diff)
    features["mink_diff_20_mean"] = np.mean(sorted_diff[:k_count])

    # Top-K% of diff (top 20% most improved tokens)
    features["topk_diff_20_mean"] = np.mean(sorted_diff[-k_count:])

    # === Text length feature ===
    features["text_length"] = len(text.split())
    features["n_tokens"] = n

    return features


def main():
    parser = argparse.ArgumentParser(description="MIA Attack Suite v4 - Rich Features")
    parser.add_argument("--target_model", type=str, default="UBC-SLIME/colx_531_smollm2-360m")
    parser.add_argument("--base_model", type=str, default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--dataset", type=str, default="UBC-SLIME/colx_531_group_project")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output_path", type=str, default="./results/mia_results.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mount_drive", action="store_true", help="Mount Google Drive for saving")
    parser.add_argument("--drive_output_dir", type=str, default="/content/drive/MyDrive/mia_results",
                        help="Google Drive directory for outputs")
    args = parser.parse_args()

    device = args.device
    random.seed(args.seed)

    # Mount Google Drive if requested
    if args.mount_drive:
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            os.makedirs(args.drive_output_dir, exist_ok=True)
            print(f"Google Drive mounted. Will save to {args.drive_output_dir}")
        except ImportError:
            print("Not running in Colab, skipping drive mount")

    # Load models
    print("Loading target model...")
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.float16
    ).to(device).eval()

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16
    ).to(device).eval()

    # Load data
    print(f"Loading dataset {args.dataset} (split={args.split})...")
    dataset = load_dataset(args.dataset, split=args.split)
    data = list(dataset)

    if args.max_samples and args.max_samples < len(data):
        data = random.sample(data, args.max_samples)

    # Run attacks
    print(f"Running MIA feature extraction on {len(data)} samples...")

    results = []
    labels = []

    for sample in tqdm(data, desc="Computing features"):
        text = sample.get("text", "")
        label = sample.get("is_member", None)
        sample_id = sample.get("id", "")

        if not text:
            continue

        # Only 2 forward passes
        target_loss, target_token_losses = compute_all_losses(
            text, target_model, tokenizer, device, args.max_length
        )
        base_loss, ref_token_losses = compute_all_losses(
            text, base_model, tokenizer, device, args.max_length
        )

        # Extract all features
        features = extract_rich_features(
            target_loss, base_loss, target_token_losses, ref_token_losses, text
        )
        features["id"] = sample_id
        features["label"] = label

        results.append(features)

        if label is not None:
            labels.append(label)

    # Quick AUC check on key metrics
    if labels:
        labels_arr = np.array(labels)
        print("\nQuick AUC check:")
        for key in ["wbc_default", "lr_score", "diff_mean", "frac_positive_diff", "mink_diff_20_mean"]:
            scores = np.array([r[key] for r in results if r["label"] is not None])
            auc = roc_auc_score(labels_arr, scores)
            print(f"  {key}: {auc:.4f}")

    # Save
    output = {"scores": results}

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    # Save locally
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    print(f"\nResults saved to {args.output_path}")

    # Also save to Google Drive if mounted
    if args.mount_drive:
        drive_path = os.path.join(args.drive_output_dir, os.path.basename(args.output_path))
        with open(drive_path, "w") as f:
            json.dump(output, f, indent=2, cls=NumpyEncoder)
        print(f"Also saved to {drive_path}")


if __name__ == "__main__":
    main()
