# -*- coding: utf-8 -*-
"""
COLX 585 - PC-MMIA: Perturbation-Calibrated MIA for VLMs
===========================================================
Milestone 6 Method

Step 1: Metadata filter (ID prefix) for non-cauldron_ln samples -> predict 0.
Step 2: For cauldron_ln samples, apply PC-MMIA (Zheng et al., EMNLP 2025).

PC-MMIA Core Idea (Zheng et al., 2025):
    Not all tokens carry equal membership signal. Some tokens are highly
    probable simply because they are easy to predict given the image context
    (generalization), while others are probable because the model has
    memorized the exact training sample (memorization).

    PC-MMIA identifies "memorization tokens" by perturbing the image
    embeddings with bidirectional Gaussian noise and observing which tokens
    change probability the most. Tokens that are sensitive to image-embedding
    perturbation lie in poorly-generalized local manifolds and better reflect
    training traces. These tokens receive higher weight in the final score.

    Final score: S(v; M) = sum_i [ w_i * log p(y_i | y<i, x; M) ]
    where w_i = softmax(delta(y_i)) and
          delta(y_i) = log p(y_i | orig) - 0.5*(log p(y_i | img+eps) + log p(y_i | img-eps))

    Key difference from pixel-space augmentation: noise is added directly
    to the image embedding tensor AFTER the visual encoder, so it is
    semantically milder and architecture-agnostic.

Reference:
    Zheng et al. "Tracing Training Footprints: A Calibration Approach for
    Membership Inference Attacks Against Multimodal Large Language Models."
    Findings of EMNLP 2025.

Usage: Mount Drive, adjust config, run on Colab with GPU.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm.notebook import tqdm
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
#TEST_SPLIT = "test"

MEMBER_PREFIX = "cauldron_ln"

SIGMA = 0.1          # Gaussian noise std — paper recommends 0.1
TAIL_RATIO = 0.5     # only score the last TAIL_RATIO fraction of assistant tokens
                     # e.g. 0.5 = skip the first 50% (generic tokens like "There is a")
                     #      1.0 = use all tokens (original PC-MMIA behaviour)
MAX_SAMPLES = None   # set small (e.g. 20) for debugging, None for full run

GDRIVE_DIR = "/content/drive/MyDrive/COLX585"
OUTPUT_CSV = os.path.join(GDRIVE_DIR, "submission_pcmmia_tail.csv")


# ============================================================
# Helper: identify assistant token positions
# ============================================================

def get_assistant_mask(full_input_ids, user_input_ids):
    """
    Returns a boolean mask of shape [seq_len] that is True for
    assistant (caption) tokens only.
    """
    full_len = full_input_ids.shape[1]
    user_len = user_input_ids.shape[1]
    mask = torch.zeros(full_len, dtype=torch.bool)
    if user_len < full_len:
        mask[user_len:] = True
    return mask


# ============================================================
# PC-MMIA score for one sample
# ============================================================

def score_pcmmia(model, processor, image, user_text, caption_text, device, sigma,
                 tail_ratio=1.0):
    """
    Compute the PC-MMIA membership score for a single image-caption pair.

    Returns a scalar float. Higher = more likely member.

    Steps:
        1. Build full (user + assistant) and user-only inputs.
        2. Register a forward hook on the image embedding projection layer
           to inject Gaussian noise into the image token embeddings.
        3. Run three forward passes: original, +noise, -noise.
        4. Compute per-token delta and softmax weights.
        5. Return weighted log-likelihood of assistant tokens.
    """

    # ---- Build inputs ----
    full_messages = [
        {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        {"role": "assistant", "content": [{"type": "text", "text": caption_text}]},
    ]
    user_messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]

    full_text = processor.apply_chat_template(full_messages, tokenize=False)
    user_text_fmt = processor.apply_chat_template(user_messages, tokenize=False, add_generation_prompt=True)

    full_inputs = processor(text=full_text, images=[image], return_tensors="pt").to(device)
    user_inputs = processor(text=user_text_fmt, images=[image], return_tensors="pt").to(device)

    if device == "cuda":
        full_inputs = {k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
                       for k, v in full_inputs.items()}

    # ---- Identify assistant token positions ----
    asst_mask = get_assistant_mask(full_inputs["input_ids"], user_inputs["input_ids"])
    asst_indices = asst_mask.nonzero(as_tuple=True)[0]  # positions in seq

    if len(asst_indices) == 0:
        return 0.0  # fallback: no assistant tokens found

    # ---- Keep only the tail fraction of assistant tokens ----
    # The first tokens of a caption (e.g. "There", "is", "a") are easy to
    # predict regardless of membership and carry little signal. Focusing on
    # the tail (content-specific tokens like object names and attributes)
    # sharpens the memorization signal.
    if tail_ratio < 1.0:
        n_total = len(asst_indices)
        n_keep  = max(1, int(n_total * tail_ratio))
        asst_indices = asst_indices[n_total - n_keep:]

    # ---- Identify image token positions ----
    tokenizer = processor.tokenizer
    image_token_id = None
    for tok_str in [processor.image_token if hasattr(processor, 'image_token') else None,
                    '<image>', '<fake_token_around_image>']:
        if tok_str is None:
            continue
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid != tokenizer.unk_token_id:
            image_token_id = tid
            break

    input_ids_list = full_inputs["input_ids"][0].tolist()
    if image_token_id is not None:
        image_positions = [i for i, t in enumerate(input_ids_list) if t == image_token_id]
    else:
        image_positions = []

    # ---- Hook factory: inject noise into image embeddings ----
    # SmolVLM merges image patch embeddings into the text embedding sequence.
    # We hook the model's inputs_embeds (after merging) via a pre-forward hook
    # on the language model backbone, injecting noise only at image positions.

    noise_tensor = [None]   # will be set before each noisy pass
    hook_handle  = [None]

    def make_embedding_hook(positions, noise):
        """
        Returns a pre-forward hook that adds `noise` to embeddings at `positions`.
        If positions is empty, adds noise to ALL non-text positions (fallback).
        """
        def hook(module, args, kwargs):
            # inputs_embeds may be in args[0] or kwargs
            if 'inputs_embeds' in kwargs and kwargs['inputs_embeds'] is not None:
                embeds = kwargs['inputs_embeds'].clone()
                if positions:
                    embeds[0, positions, :] += noise.to(embeds.device, embeds.dtype)
                kwargs['inputs_embeds'] = embeds
                return args, kwargs
            elif len(args) > 0 and isinstance(args[0], torch.Tensor) and args[0].dtype == torch.float:
                # args[0] is inputs_embeds
                embeds = args[0].clone()
                if positions:
                    embeds[0, positions, :] += noise.to(embeds.device, embeds.dtype)
                return (embeds,) + args[1:], kwargs
            return args, kwargs
        return hook

    # ---- Helper: single forward pass -> per-token log-probs ----
    def forward_pass(noise_direction=0):
        """
        noise_direction: 0 = no noise, +1 = +eps, -1 = -eps
        Returns log_probs: Tensor of shape [n_asst_tokens]
        """
        if noise_direction != 0 and image_positions:
            # Sample noise once per direction (reuse across passes of same direction)
            embed_dim = model.config.text_config.hidden_size \
                if hasattr(model.config, 'text_config') else 2048
            noise = torch.randn(len(image_positions), embed_dim) * sigma * noise_direction

            # Find the language model submodule to hook
            lm = None
            for name in ['language_model', 'model', 'transformer']:
                if hasattr(model, name):
                    lm = getattr(model, name)
                    break
            if lm is None:
                lm = model  # fallback: hook the whole model

            h = lm.register_forward_pre_hook(
                make_embedding_hook(image_positions, noise),
                with_kwargs=True
            )
        else:
            h = None

        try:
            with torch.no_grad():
                outputs = model(**full_inputs)
            logits = outputs.logits[0]  # [seq_len, vocab]
        finally:
            if h is not None:
                h.remove()

        # Shift: logits[t] predicts token[t+1]
        # So for position p, the prediction logit is at logits[p-1]
        log_probs = []
        for pos in asst_indices.tolist():
            if pos == 0:
                continue
            token_id = full_inputs["input_ids"][0, pos].item()
            lp = F.log_softmax(logits[pos - 1].float(), dim=-1)[token_id]
            log_probs.append(lp.item())

        return torch.tensor(log_probs)  # [n_asst_tokens]

    # ---- Three forward passes ----
    log_p_orig = forward_pass(0)

    if image_positions:
        log_p_plus  = forward_pass(+1)
        log_p_minus = forward_pass(-1)

        # ---- Compute delta per token (Eq. 3 in paper) ----
        # delta(y_i) = log p(y_i | orig) - 0.5*(log p(y_i | +eps) + log p(y_i | -eps))
        delta = log_p_orig - 0.5 * (log_p_plus + log_p_minus)
    else:
        # No image tokens found: fall back to uniform weights (plain log-likelihood)
        delta = torch.zeros_like(log_p_orig)

    # ---- Softmax-normalize delta -> calibration weights (Eq. 4) ----
    if delta.numel() > 1:
        weights = F.softmax(delta, dim=0)
    else:
        weights = torch.ones_like(delta)

    # ---- Weighted log-likelihood (Eq. 5) ----
    score = (weights * log_p_orig).sum().item()
    return score


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(GDRIVE_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    torch.manual_seed(42)

    # Load dataset
    ds = load_dataset(DATASET_ID, split=TEST_SPLIT)
    print(f"Total test samples: {len(ds)}")

    all_ids = ds['id']
    cauldron_indices     = [i for i, sid in enumerate(all_ids) if str(sid).startswith(MEMBER_PREFIX)]
    non_cauldron_indices = [i for i, sid in enumerate(all_ids) if not str(sid).startswith(MEMBER_PREFIX)]

    print(f"Non-cauldron_ln (prefix -> 0.0): {len(non_cauldron_indices)}")
    print(f"cauldron_ln (need PC-MMIA):       {len(cauldron_indices)}")

    # Step 1: assign 0 to all non-cauldron samples
    predictions = {}
    for i in non_cauldron_indices:
        predictions[all_ids[i]] = 0.0

    # Step 2: Load model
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
    print(f"Sigma (noise std): {SIGMA}")
    print(f"Tail ratio (fraction of assistant tokens used): {TAIL_RATIO}")

    # Step 3: Score cauldron_ln samples
    indices_to_score = cauldron_indices
    if MAX_SAMPLES is not None:
        indices_to_score = indices_to_score[:MAX_SAMPLES]

    raw_scores = {}

    for idx in tqdm(indices_to_score, desc="PC-MMIA scoring cauldron_ln"):
        example = ds[idx]

        if isinstance(example['image'], dict) and 'bytes' in example['image']:
            image = Image.open(io.BytesIO(example['image']['bytes'])).convert("RGB")
        else:
            image = example['image'].convert("RGB")

        text_parts    = example['text'].split('\n', 1)
        user_text     = text_parts[0]
        caption_text  = text_parts[1] if len(text_parts) > 1 else ""

        try:
            score = score_pcmmia(
                model, processor, image, user_text, caption_text,
                device, SIGMA, tail_ratio=TAIL_RATIO
            )
            raw_scores[example['id']] = score
        except Exception as e:
            print(f"Error on {example['id']}: {e}")
            raw_scores[example['id']] = float('-inf')

    # Step 4: Normalize -> membership probability
    # Higher weighted log-likelihood = more likely member
    score_series = pd.Series(raw_scores)
    score_series = score_series.replace(float('-inf'), score_series[score_series != float('-inf')].min())

    s_min, s_max = score_series.min(), score_series.max()
    if s_max > s_min:
        normalized = (score_series - s_min) / (s_max - s_min)
    else:
        normalized = pd.Series({k: 0.5 for k in raw_scores})

    for sid, prob in normalized.items():
        predictions[sid] = float(prob)

    # Step 5: Build and save submission
    submission = pd.DataFrame({
        'id':        list(predictions.keys()),
        'is_member': list(predictions.values()),
    })

    id_order = {sid: i for i, sid in enumerate(all_ids)}
    submission['_order'] = submission['id'].map(id_order)
    submission = submission.sort_values('_order').drop(columns='_order')
    submission.to_csv(OUTPUT_CSV, index=False)

    # Summary
    cauldron_preds     = submission[submission['id'].astype(str).str.startswith(MEMBER_PREFIX)]
    non_cauldron_preds = submission[~submission['id'].astype(str).str.startswith(MEMBER_PREFIX)]

    print(f"\nSaved to {OUTPUT_CSV}")
    print(f"\nSummary:")
    print(f"  Non-cauldron_ln : {len(non_cauldron_preds)} samples -> 0.0")
    print(f"  cauldron_ln     : {len(cauldron_preds)} samples -> PC-MMIA scores")
    print(f"  cauldron prob range : [{cauldron_preds['is_member'].min():.4f}, "
          f"{cauldron_preds['is_member'].max():.4f}]")
    print(f"  cauldron mean prob  : {cauldron_preds['is_member'].mean():.4f}")
    print(f"\nRaw score stats:")
    print(f"  mean : {score_series.mean():.4f}")
    print(f"  std  : {score_series.std():.4f}")
    print(f"  min  : {score_series.min():.4f}")
    print(f"  max  : {score_series.max():.4f}")


if __name__ == "__main__":
    main()