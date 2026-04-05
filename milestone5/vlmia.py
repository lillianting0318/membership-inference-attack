"""
COLX 531 - VLM MIA Test Prediction (Paper-Faithful)
=====================================================
Token Logit Slicing + MaxRenyi-K% as membership signal.
Adapted from Li et al. (NeurIPS 2024).

Pipeline:
  1. Feed image + instruction to VLM, generate description.
  2. Re-feed image + instruction + generated description, extract logits.
  3. Slice logits into img / inst / desp token regions.
  4. Compute MaxRenyi-K% on the description slice as membership score.
  5. Lower MaxRenyi = more confident = more likely member.

Usage:
  Mount Google Drive, adjust config, run on Colab with GPU.
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoProcessor, SmolVLMForConditionalGeneration
from PIL import Image
import io
import os

from google.colab import drive
drive.mount('/content/drive')

# ============================================================
# Config
# ============================================================

MODEL_ID = "UBC-SLIME/colx_585_vlm"
DATASET_ID = "UBC-SLIME/colx585_group_project_data"
TEST_SPLIT = "test"

ALPHA = 0.5   # Renyi order (paper default)
K = 10        # top K% most confident tokens
MAX_NEW_TOKENS = 128
MAX_SAMPLES = None  # set small for testing, None for full run

GDRIVE_DIR = "/content/drive/MyDrive/colx531"
OUTPUT_CSV = os.path.join(GDRIVE_DIR, "submission.csv")


# ============================================================
# MaxRenyi-K%
# ============================================================

def renyi_entropy(probs, alpha=0.5):
    probs = probs.clamp(min=1e-12)
    return (1.0 / (1.0 - alpha)) * torch.log(torch.sum(probs ** alpha))


def max_renyi_k_percent(logits, alpha=0.5, k=10):
    probs = torch.softmax(logits.float(), dim=-1)
    entropies = torch.stack([renyi_entropy(probs[t], alpha) for t in range(probs.shape[0])])
    n = len(entropies)
    if n == 0:
        return float('inf')
    sorted_ent, _ = torch.sort(entropies)
    top_k = max(1, int(n * k / 100))
    return sorted_ent[:top_k][-1].item()


# ============================================================
# Token slice boundaries
# ============================================================

def find_slice_boundaries(input_ids, processor):
    input_ids_list = input_ids.squeeze().tolist()
    tokenizer = processor.tokenizer

    image_token_id = None
    if hasattr(processor, 'image_token'):
        image_token_id = tokenizer.convert_tokens_to_ids(processor.image_token)
    if image_token_id is None:
        for tok_str in ['<image>', '<fake_token_around_image>']:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid != tokenizer.unk_token_id:
                image_token_id = tid
                break

    img_positions = [i for i, t in enumerate(input_ids_list) if t == image_token_id]

    assistant_positions = []
    for i in range(len(input_ids_list)):
        decoded_so_far = tokenizer.decode(input_ids_list[:i+1], skip_special_tokens=False)
        if decoded_so_far.rstrip().endswith("Assistant:"):
            assistant_positions.append(i)

    if not assistant_positions:
        marker_ids = tokenizer.encode("Assistant:", add_special_tokens=False)
        for i in range(len(input_ids_list) - len(marker_ids) + 1):
            if input_ids_list[i:i+len(marker_ids)] == marker_ids:
                assistant_positions.append(i + len(marker_ids) - 1)

    img_start = img_positions[0] if img_positions else 0
    img_end = img_positions[-1] + 1 if img_positions else 0

    if assistant_positions:
        last_assistant = assistant_positions[-1]
        inst_start = img_end
        inst_end = last_assistant + 1
        desp_start = last_assistant + 1
        desp_end = len(input_ids_list)
    else:
        inst_start = img_end
        inst_end = len(input_ids_list)
        desp_start = inst_end
        desp_end = inst_end

    return {
        'img': (img_start, img_end),
        'inst': (inst_start, inst_end),
        'desp': (desp_start, desp_end),
    }


# ============================================================
# Two-stage inference
# ============================================================

def score_sample(model, processor, image, user_text, device, alpha, k, max_new_tokens):
    """
    Stage 1: Generate description from image + instruction.
    Stage 2: Re-feed image + instruction + description, extract logits.
    Return MaxRenyi-K% on the description slice.
    """

    # Stage 1: generate
    gen_messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]
    gen_text = processor.apply_chat_template(gen_messages, tokenize=False, add_generation_prompt=True)
    gen_inputs = processor(text=gen_text, images=[image], return_tensors="pt").to(device)
    if device == "cuda":
        gen_inputs = {k_: v.to(torch.bfloat16) if v.dtype == torch.float32 else v for k_, v in gen_inputs.items()}

    with torch.no_grad():
        gen_output = model.generate(**gen_inputs, max_new_tokens=max_new_tokens, do_sample=False)

    prompt_len = gen_inputs["input_ids"].shape[1]
    generated_ids = gen_output[0, prompt_len:]
    generated_description = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Stage 2: re-feed for logits
    infer_messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": generated_description}]},
    ]
    infer_text = processor.apply_chat_template(infer_messages, tokenize=False)
    infer_inputs = processor(text=infer_text, images=[image], return_tensors="pt").to(device)
    if device == "cuda":
        infer_inputs = {k_: v.to(torch.bfloat16) if v.dtype == torch.float32 else v for k_, v in infer_inputs.items()}

    with torch.no_grad():
        logits = model(**infer_inputs).logits[0]

    # Slice description tokens and score
    slices = find_slice_boundaries(infer_inputs["input_ids"], processor)
    start, end = slices['desp']

    if end <= start:
        return float('inf')

    return max_renyi_k_percent(logits[start:end], alpha=alpha, k=k)


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(GDRIVE_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    processor.image_processor.max_image_size = {"longest_edge": 512}

    model = SmolVLMForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        _attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    model.eval()
    print("Model loaded.")

    ds = load_dataset(DATASET_ID, split=TEST_SPLIT)
    if MAX_SAMPLES:
        ds = ds.select(range(min(MAX_SAMPLES, len(ds))))
    print(f"Test samples: {len(ds)}")

    results = []
    for idx in tqdm(range(len(ds)), desc="Scoring"):
        example = ds[idx]

        if isinstance(example['image'], dict) and 'bytes' in example['image']:
            image = Image.open(io.BytesIO(example['image']['bytes'])).convert("RGB")
        else:
            image = example['image'].convert("RGB")

        user_text = example['text'].split('\n', 1)[0]

        try:
            score = score_sample(
                model, processor, image, user_text,
                device, ALPHA, K, MAX_NEW_TOKENS,
            )
            results.append({"id": example["id"], "maxrenyi_desp": score})
        except Exception as e:
            print(f"Error on sample {idx} (id={example.get('id', '?')}): {e}")
            results.append({"id": example["id"], "maxrenyi_desp": float('inf')})

    df = pd.DataFrame(results)

    # Lower MaxRenyi = more confident = more likely member
    # Invert and normalize to [0, 1] probability
    scores = df["maxrenyi_desp"].replace(float('inf'), df["maxrenyi_desp"][df["maxrenyi_desp"] != float('inf')].max())
    df["is_member"] = 1 - (scores - scores.min()) / (scores.max() - scores.min())

    submission = df[["id", "is_member"]]
    submission.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")
    print(f"Prob range: [{df['is_member'].min():.4f}, {df['is_member'].max():.4f}]")
    print(submission.head(10))


if __name__ == "__main__":
    main()