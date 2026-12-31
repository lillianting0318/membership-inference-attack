import os
import io
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, SmolVLMForConditionalGeneration
from tqdm.auto import tqdm

# =========================
# 0. Setup
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model_id = "UBC-SLIME/colx_585_vlm"
dataset_id = "UBC-SLIME/colx585_group_project_data"

script_dir = os.path.dirname(os.path.abspath(__file__))

# Scoring mode options for perturbation-based scoring:
#   neg_loss       -> score = loss_perturbed - loss_original
#   pos_loss       -> score = loss_original - loss_perturbed
#   neg_norm_loss  -> score = (loss_perturbed - loss_original) / valid_token_count
score_mode = os.environ.get("SCORE_MODE", "neg_loss")

# Optional quick debugging slices, e.g. VAL_SPLIT="validation[:50]"
val_split = os.environ.get("VAL_SPLIT", "validation")
test_split = os.environ.get("TEST_SPLIT", "test")

print("Score mode:", score_mode)
print("Validation split:", val_split)
print("Test split:", test_split)
print("Output directory:", script_dir)

# 1. Load processor + model
processor = AutoProcessor.from_pretrained(model_id)
processor.image_processor.do_image_splitting = False
processor.image_processor.size = {"longest_edge": 512}
processor.image_processor.max_image_size = {"longest_edge": 512}

model = SmolVLMForConditionalGeneration.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    _attn_implementation="sdpa",
    trust_remote_code=True
).to(device)

model.eval()
print("Model loaded.")

# 2. Helper functions
def load_image(example):
    """
    Convert dataset image field into PIL image.
    """
    if isinstance(example["image"], dict) and "bytes" in example["image"]:
        image = Image.open(io.BytesIO(example["image"]["bytes"])).convert("RGB")
    else:
        image = example["image"].convert("RGB")
    return image


def split_text(example_text):
    """
    The notebook assumes the text contains:
    user prompt + newline + assistant text
    """
    parts = example_text.split("\n", 1)
    user_text = parts[0]
    assistant_text = parts[1] if len(parts) > 1 else ""
    return user_text, assistant_text


def build_inputs(example):
    """
    Build processor inputs and compute the boundary between user-only and full prompt.
    """
    image = load_image(example)
    user_text, assistant_text = split_text(example["text"])

    # Full messages (user + assistant)
    messages_full = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text}
            ]
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": assistant_text}
            ]
        }
    ]

    # User-only messages (no assistant)
    messages_user = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text}
            ]
        }
    ]

    full_text = processor.apply_chat_template(messages_full, tokenize=False)
    user_text_only = processor.apply_chat_template(messages_user, tokenize=False)

    # Tokenize both
    inputs_full = processor(
        text=full_text,
        images=[image],
        return_tensors="pt"
    )

    inputs_user = processor(
        text=user_text_only,
        images=[image],
        return_tensors="pt"
    )

    inputs_full = {k: v.to(device) for k, v in inputs_full.items()}
    inputs_user = {k: v.to(device) for k, v in inputs_user.items()}

    if device == "cuda":
        for d in (inputs_full, inputs_user):
            for k, v in d.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    d[k] = v.to(torch.bfloat16)

    # Boundary index: length of user-only prompt
    user_len = inputs_user["input_ids"].shape[1]

    return inputs_full, user_len


def perturb_image_tensor(pixel_values, eps=0.05):
    """
    Add small Gaussian noise to image tensor for a simplified perturbation-based score.
    """
    noise = torch.randn_like(pixel_values) * eps
    perturbed = pixel_values + noise
    return torch.clamp(perturbed, 0.0, 1.0)


def compute_score(example):
    """
    Simplified perturbation-based score inspired by PC-MMIA.

    Score = loss(perturbed image) - loss(original image)
    or its sign-flipped / normalized variants depending on score_mode.
    """
    inputs, user_len = build_inputs(example)

    labels = inputs["input_ids"].clone()
    labels[:] = -100
    labels[:, user_len:] = inputs["input_ids"][:, user_len:]

    valid_token_count = (labels != -100).sum().item()

    # Fallback to full-sequence loss if no assistant tokens are detected
    if valid_token_count == 0:
        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        valid_token_count = (labels != -100).sum().item()
        if valid_token_count == 0:
            return -1e9

    with torch.no_grad():
        outputs_orig = model(**inputs, labels=labels)
        loss_orig = outputs_orig.loss.item()

    # Create perturbed copy of inputs
    inputs_perturbed = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs_perturbed[k] = v.clone()
        else:
            inputs_perturbed[k] = v

    if "pixel_values" not in inputs_perturbed:
        return -1e9

    inputs_perturbed["pixel_values"] = perturb_image_tensor(inputs_perturbed["pixel_values"])

    with torch.no_grad():
        outputs_pert = model(**inputs_perturbed, labels=labels)
        loss_pert = outputs_pert.loss.item()

    delta = loss_pert - loss_orig

    if score_mode == "neg_loss":
        return delta
    if score_mode == "pos_loss":
        return -delta
    if score_mode == "neg_norm_loss":
        return delta / valid_token_count

    raise ValueError(
        f"Unsupported SCORE_MODE='{score_mode}'. "
        "Use one of: neg_loss, pos_loss, neg_norm_loss."
    )


# 3. Sanity check on one sample
ds_val_sample = load_dataset(dataset_id, split="validation[:1]")
sample = ds_val_sample[0]
sample_score = compute_score(sample)
print("Sanity check score:", sample_score)
print("Sanity check id:", sample["id"])

# 4. Run on validation
# Useful for debugging and checking output format.
ds_val = load_dataset(dataset_id, split=val_split)

# Debug: Track approximate span miss count (not precise per call)
span_miss_count = 0

val_results = []
for example in tqdm(ds_val, desc="Scoring validation"):
    score = compute_score(example)
    row = {
        "id": example["id"],
        "score": score
    }
    if "label" in example:
        row["label"] = example["label"]
    val_results.append(row)

# After validation loop, print span miss fallback info:
print("Span miss fallback used (approx count not tracked precisely per call).")

val_df = pd.DataFrame(val_results)
validation_filename = f"validation_scores_{score_mode}.csv"
validation_path = os.path.join(script_dir, validation_filename)
val_df.to_csv(validation_path, index=False)
print(f"Saved {validation_path}")

# 5. Run on test and create submission
ds_test = load_dataset(dataset_id, split=test_split)

test_results = []
for example in tqdm(ds_test, desc="Scoring test"):
    score = compute_score(example)
    test_results.append({
        "id": example["id"],
        "score": score
    })

submission_df = pd.DataFrame(test_results)
submission_filename = f"submission_{score_mode}.csv"
submission_path = os.path.join(script_dir, submission_filename)
submission_df.to_csv(submission_path, index=False)
print(f"Saved {submission_path}")
print(submission_df.head())
print("Done.")