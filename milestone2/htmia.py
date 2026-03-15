import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"

# target = fine-tuned model
target_model = AutoModelForCausalLM.from_pretrained(
    "UBC-SLIME/colx_531_smollm2-135m"
).to(device)
target_model.eval()

# reference = original base model
reference_model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M"
).to(device)
reference_model.eval()

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset("UBC-SLIME/colx_531_group_project")
test_data = dataset["test"]

def ht_mia_score(text, alpha=0.1, min_k=5, max_k=50, max_length=256):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        out_t = target_model(**inputs)
        out_r = reference_model(**inputs)

    logits_t = out_t.logits[:, :-1, :]
    logits_r = out_r.logits[:, :-1, :]
    labels = input_ids[:, 1:]

    probs_t = torch.softmax(logits_t, dim=-1)
    probs_r = torch.softmax(logits_r, dim=-1)

    # ground-truth next-token probabilities
    p_t = probs_t.gather(-1, labels.unsqueeze(-1)).squeeze(-1).squeeze(0)
    p_r = probs_r.gather(-1, labels.unsqueeze(-1)).squeeze(-1).squeeze(0)

    L = p_t.shape[0]
    K = min(max_k, max(min_k, int(alpha * L)))
    K = min(K, L)

    if K == 0:
        return 0.5

    # select hard tokens: smallest target probabilities
    hard_idx = torch.argsort(p_t)[:K]

    # HT-MIA score: fraction of hard tokens where target beats reference
    score = (p_t[hard_idx] > p_r[hard_idx]).float().mean().item()
    return score

scores = []
ids = []

for ex in test_data:
    ids.append(ex["id"])
    scores.append(ht_mia_score(ex["text"]))

submission = pd.DataFrame({
    "id": ids,
    "is_member": scores
})

submission.to_csv("submission_htmia_135m.csv", index=False)