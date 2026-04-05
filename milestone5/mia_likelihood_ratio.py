import os
import io
import torch
import pandas as pd
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForVision2Seq, SmolVLMForConditionalGeneration
from tqdm.auto import tqdm

# =========================
# 0. Setup
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model_id_target    = "UBC-SLIME/colx_585_vlm"
model_id_reference = "HuggingFaceTB/SmolVLM-256M-Instruct"  # same vocab/dims, idefics3 class
dataset_id         = "UBC-SLIME/colx585_group_project_data"

script_dir = os.path.dirname(os.path.abspath(__file__))

val_split  = os.environ.get("VAL_SPLIT",  "validation")
test_split = os.environ.get("TEST_SPLIT", "test")

print("Target   :", model_id_target)
print("Reference:", model_id_reference)
print("Val split:", val_split, "  Test split:", test_split)

# =========================
# 1. Load processors + models
# Each model uses its own processor because image patch sizes differ
# (target: 512px, reference idefics3: 364px).
# Both share the same text vocabulary (49280 tokens) so assistant
# token IDs are identical — labels built from one apply to both.
# =========================
dtype = torch.bfloat16 if device == "cuda" else torch.float32

proc_target = AutoProcessor.from_pretrained(model_id_target)
proc_target.image_processor.do_image_splitting = False
proc_target.image_processor.size = {"longest_edge": 512}
proc_target.image_processor.max_image_size = {"longest_edge": 512}

proc_ref = AutoProcessor.from_pretrained(model_id_reference)
proc_ref.image_processor.do_image_splitting = False

target = SmolVLMForConditionalGeneration.from_pretrained(
    model_id_target,
    dtype=dtype,
    _attn_implementation="sdpa",
    trust_remote_code=True,
).to(device)
target.eval()
print("Target model loaded.")

reference = AutoModelForVision2Seq.from_pretrained(
    model_id_reference,
    torch_dtype=dtype,
    _attn_implementation="sdpa",
    trust_remote_code=True,
).to(device)
reference.eval()
print("Reference model loaded.")

# =========================
# 2. Helper functions
# =========================
def load_image(example):
    if isinstance(example["image"], dict) and "bytes" in example["image"]:
        return Image.open(io.BytesIO(example["image"]["bytes"])).convert("RGB")
    return example["image"].convert("RGB")


def split_text(example_text):
    parts = example_text.split("\n", 1)
    return parts[0], (parts[1] if len(parts) > 1 else "")


def build_inputs_for_processor(proc, example, image):
    """Build full inputs and user_len boundary for a given processor."""
    user_text, assistant_text = split_text(example["text"])

    messages_full = [
        {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text",  "text": assistant_text}]},
    ]
    messages_user = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]

    full_text      = proc.apply_chat_template(messages_full, tokenize=False)
    user_text_only = proc.apply_chat_template(messages_user, tokenize=False)

    inputs_full = proc(text=full_text,      images=[image], return_tensors="pt")
    inputs_user = proc(text=user_text_only, images=[image], return_tensors="pt")

    inputs_full = {k: v.to(device) for k, v in inputs_full.items()}
    inputs_user = {k: v.to(device) for k, v in inputs_user.items()}

    if device == "cuda":
        for d in (inputs_full, inputs_user):
            for k, v in d.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    d[k] = v.to(dtype)

    user_len = inputs_user["input_ids"].shape[1]
    return inputs_full, user_len


def build_assistant_labels(inputs, user_len):
    labels = inputs["input_ids"].clone()
    labels[:] = -100
    labels[:, user_len:] = inputs["input_ids"][:, user_len:]

    if (labels != -100).sum().item() == 0:
        labels = inputs["input_ids"].clone()
        labels[labels == proc_target.tokenizer.pad_token_id] = -100

    return labels

# =========================
# 3. Likelihood ratio score
# score = loss_reference - loss_target
# Members: fine-tuning pulls down target loss → positive score
# =========================
@torch.no_grad()
def compute_score(example):
    image = load_image(example)

    # Target inputs
    inputs_t, user_len_t = build_inputs_for_processor(proc_target, example, image)
    labels_t = build_assistant_labels(inputs_t, user_len_t)

    if (labels_t != -100).sum().item() == 0:
        return 0.0

    loss_t = target(**inputs_t, labels=labels_t).loss.item()

    # Reference inputs (separate processor — different image patch size)
    inputs_r, user_len_r = build_inputs_for_processor(proc_ref, example, image)
    labels_r = build_assistant_labels(inputs_r, user_len_r)

    if (labels_r != -100).sum().item() == 0:
        return 0.0

    loss_r = reference(**inputs_r, labels=labels_r).loss.item()

    # Empirically: members score higher on (loss_t - loss_r).
    # The reference (SmolVLM-256M-Instruct, broadly instruction-tuned) has
    # lower loss on member captions than the narrowly fine-tuned target,
    # making loss_t > loss_r for members. Val AUC = 0.73.
    return loss_t - loss_r


# =========================
# 4. Sanity check
# =========================
ds_sanity = load_dataset(dataset_id, split="validation[:3]")
for sample in ds_sanity:
    score = compute_score(sample)
    print(f"id: {sample['id']}  is_member: {sample['is_member']}  score: {score:.4f}")

# =========================
# 5. Run on validation
# =========================
ds_val = load_dataset(dataset_id, split=val_split)
print(f"\nScoring {len(ds_val)} validation samples...")

val_results = []
for example in tqdm(ds_val, desc="Scoring validation"):
    val_results.append({"id": example["id"], "score": compute_score(example)})

val_df = pd.DataFrame(val_results)
val_df.to_csv(os.path.join(script_dir, "validation_scores_likelihood_ratio.csv"), index=False)
print("Saved validation_scores_likelihood_ratio.csv")

try:
    from sklearn.metrics import roc_auc_score
    import numpy as np
    y_true = np.array(ds_val["is_member"])
    auc = roc_auc_score(y_true, val_df["score"].values)
    print(f"Validation AUC: {auc:.4f}")
except Exception as e:
    print("AUC error:", e)

# =========================
# 6. Run on test — submission
# =========================
ds_test = load_dataset(dataset_id, split=test_split)
print(f"\nScoring {len(ds_test)} test samples...")

test_results = []
for example in tqdm(ds_test, desc="Scoring test"):
    test_results.append({"id": example["id"], "score": compute_score(example)})

submission_df = pd.DataFrame(test_results)
submission_df.to_csv(os.path.join(script_dir, "submission_likelihood_ratio.csv"), index=False)
print("Saved submission_likelihood_ratio.csv")
print(submission_df.head())
print("Done.")
