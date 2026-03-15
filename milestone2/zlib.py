# %%
import zlib
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm

# 1. Load dataset
dataset = load_dataset("UBC-SLIME/colx_531_group_project")
test_data = dataset['test']

# 2. Load model and tokenizer
model_name = "UBC-SLIME/colx_531_smollm2-135m"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()

# 3. Compute zlib-based MIA score
def get_mia_score(text, model, tokenizer, device, max_length=512):
    # Model loss
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss.item()

    # Zlib compression length
    zlib_len = len(zlib.compress(text.encode("utf-8")))

    # Score: lower loss relative to zlib complexity = more likely member
    # Negative loss / zlib_len -> higher means more likely member
    score = -loss / np.log(zlib_len)
    return score

# 4. Run on test set
scores = []
for i in tqdm(range(len(test_data)), desc="Computing MIA scores"):
    text = test_data[i]['text']
    score = get_mia_score(text, model, tokenizer, device)
    scores.append(score)

# 5. Create submission
submission = pd.DataFrame({
    'id': test_data['id'],
    'is_member': scores
})

submission.to_csv("submission_zlib.csv", index=False)
print(f"Submission saved: {len(submission)} entries")
print(submission.head())

# %%
from sklearn.metrics import roc_auc_score, roc_curve
# ============================================
# 1. Dev set scoring
# ============================================
dev_data = dataset['validation']
dev_scores = []
dev_labels = []
dev_loss_only = []

for i in tqdm(range(len(dev_data)), desc="Dev MIA scores"):
    text = dev_data[i]['text']
    label = dev_data[i]['is_member']

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss.item()

    zlib_len = len(zlib.compress(text.encode("utf-8")))
    score = -loss / np.log(zlib_len)

    dev_scores.append(score)
    dev_labels.append(label)
    dev_loss_only.append(-loss)

# ============================================
# 2. Calculate metrics
# ============================================
auc_zlib = roc_auc_score(dev_labels, dev_scores)
auc_loss = roc_auc_score(dev_labels, dev_loss_only)
fpr, tpr, _ = roc_curve(dev_labels, dev_scores)
idx = np.searchsorted(fpr, 0.1)
tpr_at_fpr01 = tpr[idx]

print(f"Loss-only AUC:       {auc_loss:.4f}")
print(f"Zlib-normalized AUC: {auc_zlib:.4f}")
print(f"TPR@FPR=0.1:         {tpr_at_fpr01:.4f}")

# %%
import matplotlib.pyplot as plt

# ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Zlib MIA (AUC={auc_zlib:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.axvline(x=0.1, color='r', linestyle=':', label=f'FPR=0.1 (TPR={tpr_at_fpr01:.4f})')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Membership Inference Attack')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("roc_curve.png", dpi=150, bbox_inches='tight')
plt.show()

# Score Distribution
member_scores = [s for s, l in zip(dev_scores, dev_labels) if l == 1]
non_member_scores = [s for s, l in zip(dev_scores, dev_labels) if l == 0]

plt.figure(figsize=(8, 5))
plt.hist(member_scores, bins=50, alpha=0.6, label=f'Member (n={len(member_scores)})', color='red')
plt.hist(non_member_scores, bins=50, alpha=0.6, label=f'Non-Member (n={len(non_member_scores)})', color='blue')
plt.xlabel('MIA Score (-loss / log(zlib_len))')
plt.ylabel('Count')
plt.title('Score Distribution: Members vs Non-Members')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("score_distribution.png", dpi=150, bbox_inches='tight')
plt.show()

# Summary
print(f"\n=== Summary Statistics ===")
print(f"Member scores:     mean={np.mean(member_scores):.4f}, std={np.std(member_scores):.4f}")
print(f"Non-member scores: mean={np.mean(non_member_scores):.4f}, std={np.std(non_member_scores):.4f}")
print(f"Score gap:         {np.mean(member_scores) - np.mean(non_member_scores):.4f}")
