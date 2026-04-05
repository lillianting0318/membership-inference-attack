import os
import io
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, SmolVLMForConditionalGeneration
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score

# =========================
# 0. Setup
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model_id   = "UBC-SLIME/colx_585_vlm"
dataset_id = "UBC-SLIME/colx585_group_project_data"

script_dir = os.path.dirname(os.path.abspath(__file__))

# Full temperature grid — used for one forward pass; subset selection happens post-hoc
TEMPERATURES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

# Candidate subsets to ablate (point 4: don't assume the full range is optimal)
T_SUBSETS = {
    "full":        [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
    "super_unity": [1.0, 1.25, 1.5, 2.0, 3.0],
    "sub_unity":   [0.5, 0.75, 1.0],
    "extremes":    [0.5, 3.0],
}

# Set sizes to evaluate for set-level inference (point 1)
SET_SIZES = [5, 10, 20, 50]
N_SETS    = 500   # sets drawn per class per k

val_split  = os.environ.get("VAL_SPLIT",  "validation")
test_split = os.environ.get("TEST_SPLIT", "test")

print("Temperatures:", TEMPERATURES)
print("Val split:", val_split, "  Test split:", test_split)
print("Output dir:", script_dir)

# =========================
# 1. Load processor + model
# =========================
processor = AutoProcessor.from_pretrained(model_id)
processor.image_processor.do_image_splitting = False
processor.image_processor.size = {"longest_edge": 512}
processor.image_processor.max_image_size = {"longest_edge": 512}

model = SmolVLMForConditionalGeneration.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    _attn_implementation="sdpa",
    trust_remote_code=True,
).to(device)
model.eval()
print("Model loaded.")

# =========================
# 2. Helper functions (from baseline.py)
# =========================
def load_image(example):
    if isinstance(example["image"], dict) and "bytes" in example["image"]:
        return Image.open(io.BytesIO(example["image"]["bytes"])).convert("RGB")
    return example["image"].convert("RGB")


def split_text(example_text):
    parts = example_text.split("\n", 1)
    user_text      = parts[0]
    assistant_text = parts[1] if len(parts) > 1 else ""
    return user_text, assistant_text


def build_inputs(example):
    image = load_image(example)
    user_text, assistant_text = split_text(example["text"])

    messages_full = [
        {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text",  "text": assistant_text}]},
    ]
    messages_user = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]

    full_text      = processor.apply_chat_template(messages_full, tokenize=False)
    user_text_only = processor.apply_chat_template(messages_user, tokenize=False)

    inputs_full = processor(text=full_text,      images=[image], return_tensors="pt")
    inputs_user = processor(text=user_text_only, images=[image], return_tensors="pt")

    inputs_full = {k: v.to(device) for k, v in inputs_full.items()}
    inputs_user = {k: v.to(device) for k, v in inputs_user.items()}

    if device == "cuda":
        for d in (inputs_full, inputs_user):
            for k, v in d.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    d[k] = v.to(torch.bfloat16)

    user_len = inputs_user["input_ids"].shape[1]
    return inputs_full, user_len


def build_assistant_labels(inputs, user_len):
    labels = inputs["input_ids"].clone()
    labels[:] = -100
    labels[:, user_len:] = inputs["input_ids"][:, user_len:]

    if (labels != -100).sum().item() == 0:
        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100

    return labels

# =========================
# 3. Temperature sensitivity attack
# =========================
def loss_at_temperature(logits, labels, T):
    scaled       = (logits / T).float()
    shift_logits = scaled[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().long()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    ).item()


def slope(losses, temps):
    """
    Linear regression slope of loss ~ a + b*T.
    Members are expected to have a steeper positive slope: they start at low
    loss (confident at low T) and rise sharply as T increases toward uniform.
    (Point 2: captures direction, not just magnitude; point 5: more stable than var.)
    """
    return float(np.polyfit(temps, losses, 1)[0])


@torch.no_grad()
def score_example(example):
    """
    Single forward pass. Returns the full loss vector across TEMPERATURES so
    that temperature ablation can be done post-hoc without re-running the model.
    Returns None if no assistant tokens found.
    """
    inputs, user_len = build_inputs(example)
    labels           = build_assistant_labels(inputs, user_len)

    if (labels != -100).sum().item() == 0:
        return None

    logits = model(**inputs).logits
    return [loss_at_temperature(logits, labels, T) for T in TEMPERATURES]


# =========================
# 4. Sanity check
# =========================
ds_sanity = load_dataset(dataset_id, split="validation[:1]")
sample    = ds_sanity[0]
losses_s  = score_example(sample)
print(f"Sanity check id: {sample['id']}")
print(f"  per-T losses : {dict(zip(TEMPERATURES, [round(l,4) for l in losses_s]))}")
print(f"  slope (full) : {slope(losses_s, TEMPERATURES):.4f}")

# =========================
# 5. Run on validation — collect full loss vectors
# =========================
ds_val = load_dataset(dataset_id, split=val_split)
print(f"\nScoring {len(ds_val)} validation samples...")

val_records = []
for example in tqdm(ds_val, desc="Scoring validation"):
    lv = score_example(example)
    val_records.append({
        "id":        example["id"],
        "is_member": int(example["is_member"]),
        "losses":    lv if lv is not None else [0.0] * len(TEMPERATURES),
    })

y_true = np.array([r["is_member"] for r in val_records])

# =========================
# 6. Temperature subset ablation (point 4)
# =========================
print("\n=== Temperature Subset Ablation (sample-level AUC) ===")
best_name, best_auc, best_temps = None, 0.0, None

for name, temps in T_SUBSETS.items():
    idx    = [TEMPERATURES.index(t) for t in temps]
    scores = np.array([slope([r["losses"][i] for i in idx], temps) for r in val_records])
    auc    = roc_auc_score(y_true, scores)
    marker = "  <-- best" if auc > best_auc else ""
    print(f"  {name:15s}  AUC={auc:.4f}{marker}")
    if auc > best_auc:
        best_auc, best_name, best_temps = auc, name, temps

print(f"\nUsing subset '{best_name}' for submission (val AUC={best_auc:.4f})")

best_idx   = [TEMPERATURES.index(t) for t in best_temps]
val_scores = np.array([slope([r["losses"][i] for i in best_idx], best_temps) for r in val_records])

# Save validation CSV (id, score) — same format as baseline.py
val_df = pd.DataFrame({"id": [r["id"] for r in val_records], "score": val_scores})
val_df.to_csv(os.path.join(script_dir, "validation_scores_temp_sensitivity.csv"), index=False)
print("Saved validation_scores_temp_sensitivity.csv")

# =========================
# 7. Set-level inference with z-test (points 1 & 3)
#
# Null distribution estimated from validation non-members.
# For each set size k, draw N_SETS member sets and N_SETS non-member sets,
# compute z = (mean_set_score - mu_null) / (sigma_null / sqrt(k)),
# then evaluate AUC of z-scores vs. true set labels.
# =========================
null_scores   = val_scores[y_true == 0]
member_scores = val_scores[y_true == 1]
mu_null    = null_scores.mean()
sigma_null = null_scores.std()

print(f"\n=== Set-Level Inference with Z-test ===")
print(f"Null distribution (non-members): mean={mu_null:.4f}, std={sigma_null:.4f}")
print(f"Member distribution:             mean={member_scores.mean():.4f}, std={member_scores.std():.4f}")
print(f"\n{'k':>4}   {'AUC (z-test)':>14}   {'AUC (raw mean)':>14}")
print("-" * 40)

rng = np.random.default_rng(42)

for k in SET_SIZES:
    set_labels  = []
    z_scores    = []
    raw_means   = []

    for label, pool in [(1, member_scores), (0, null_scores)]:
        for _ in range(N_SETS):
            idx        = rng.choice(len(pool), min(k, len(pool)), replace=False)
            mean_score = pool[idx].mean()
            z          = (mean_score - mu_null) / (sigma_null / np.sqrt(k))
            z_scores.append(z)
            raw_means.append(mean_score)
            set_labels.append(label)

    auc_z   = roc_auc_score(set_labels, z_scores)
    auc_raw = roc_auc_score(set_labels, raw_means)
    print(f"{k:>4}   {auc_z:>14.4f}   {auc_raw:>14.4f}")

# =========================
# 8. Run on test — submission
# =========================
ds_test = load_dataset(dataset_id, split=test_split)
print(f"\nScoring {len(ds_test)} test samples...")

test_records = []
for example in tqdm(ds_test, desc="Scoring test"):
    lv = score_example(example)
    test_records.append({
        "id":     example["id"],
        "losses": lv if lv is not None else [0.0] * len(TEMPERATURES),
    })

test_scores   = np.array([slope([r["losses"][i] for i in best_idx], best_temps) for r in test_records])
submission_df = pd.DataFrame({"id": [r["id"] for r in test_records], "score": test_scores})
submission_df.to_csv(os.path.join(script_dir, "submission_temp_sensitivity.csv"), index=False)
print("Saved submission_temp_sensitivity.csv")
print(submission_df.head())
print("Done.")
