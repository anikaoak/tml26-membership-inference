import os
import sys
import torch
import torch.nn as nn
import pandas as pd
import requests
import argparse
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms
from sklearn.metrics import roc_curve

BASE       = Path(__file__).parent
PUB_PATH   = BASE / "pub.pt"
PRIV_PATH  = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

BASE_URL = "http://34.63.153.158"
API_KEY  = "Trial"
TASK_ID  = "01-mia"

class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids       = []
        self.imgs      = []
        self.labels    = []
        self.transform = transform
    def __getitem__(self, index):
        id_  = self.ids[index]
        img  = self.imgs[index]
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return id_, img, label
    def __len__(self):
        return len(self.ids)

class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []
    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]

print("Loading datasets...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

MEAN = [0.7406, 0.5331, 0.7059]
STD  = [0.1491, 0.1864, 0.1301]
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])
pub_ds.transform  = transform
priv_ds.transform = transform
print(f"Public: {len(pub_ds)} | Private: {len(priv_ds)}")

print("Loading model...")
model = resnet18(weights=None)
model.conv1   = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
model.maxpool = nn.Identity()
model.fc      = nn.Linear(512, 9)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model     = model.to(device)
criterion = nn.CrossEntropyLoss(reduction='none')
print(f"Device: {device}")

# ── Step 1: Compute base losses ───────────────────────────────────────────
def get_losses(dataset, desc):
    losses, ids, classes = [], [], []
    print(f"\n{desc}...")
    with torch.no_grad():
        for i in range(len(dataset)):
            if i % 1000 == 0:
                print(f"  {i}/{len(dataset)} done...")
            try:
                id_, img, label, _ = dataset[i]
            except:
                id_, img, label = dataset[i]
            img_t   = img.unsqueeze(0).to(device)
            label_t = torch.tensor([label]).to(device)
            loss    = criterion(model(img_t), label_t).item()
            losses.append(loss)
            ids.append(id_)
            classes.append(label)
    return np.array(losses), ids, np.array(classes)

print("\n========== STEP 1: BASE LOSSES ==========")
pub_losses,  pub_ids,  pub_cls  = get_losses(pub_ds,  "Public data")
priv_losses, priv_ids, priv_cls = get_losses(priv_ds, "Private data")
pub_membership = np.array([int(pub_ds[i][3]) for i in range(len(pub_ds))])

# ── Step 2: Loss stability under noise ────────────────────────────────────
# Members have STABLE low loss (std=0.06)
# Non-members have UNSTABLE high loss (std=0.34)
# We measure stability by adding small noise N times
# and computing std of resulting losses
# Low std = stable = likely member

print("\n========== STEP 2: LOSS STABILITY UNDER NOISE ==========")
N_NOISE   = 20     # number of noisy versions
NOISE_STD = 0.03   # small noise
np.random.seed(42)

def compute_stability(dataset, desc):
    mean_losses = []
    std_losses  = []
    print(f"\n{desc}...")
    with torch.no_grad():
        for i in range(len(dataset)):
            if i % 500 == 0:
                print(f"  {i}/{len(dataset)} done...")
            try:
                id_, img, label, _ = dataset[i]
            except:
                id_, img, label = dataset[i]
            label_t = torch.tensor([label]).to(device)
            noisy_losses = []
            for _ in range(N_NOISE):
                noise     = torch.randn_like(img) * NOISE_STD
                noisy_img = (img + noise).unsqueeze(0).to(device)
                loss      = criterion(model(noisy_img), label_t).item()
                noisy_losses.append(loss)
            mean_losses.append(np.mean(noisy_losses))
            std_losses.append(np.std(noisy_losses))
    return np.array(mean_losses), np.array(std_losses)

pub_mean_noise,  pub_std_noise  = compute_stability(pub_ds,  "Public stability")
priv_mean_noise, priv_std_noise = compute_stability(priv_ds, "Private stability")

def normalize(arr):
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-10:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)

def eval_tpr(labels, scores, threshold=0.05):
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(fpr, threshold)
    return float(tpr[min(idx, len(tpr)-1)])

# ── Step 3: Test all signal combinations ─────────────────────────────────
print("\n========== STEP 3: TESTING SIGNALS ==========")

# Base percentile scores (our best so far)
all_losses = np.concatenate([pub_losses, priv_losses])
all_cls    = np.concatenate([pub_cls,    priv_cls])
n_pub      = len(pub_losses)

base_pub  = np.zeros(len(pub_losses))
base_priv = np.zeros(len(priv_losses))
for cls in range(9):
    cls_mask   = (all_cls == cls)
    cls_losses = all_losses[cls_mask]
    cls_idx    = np.where(cls_mask)[0]
    for global_j in cls_idx:
        pct = np.mean(cls_losses > all_losses[global_j])
        if global_j < n_pub:
            base_pub[global_j] = pct
        else:
            base_priv[global_j - n_pub] = pct

# Individual signals
signals = {
    "base_percentile":    (base_pub,              base_priv),
    "raw_loss":           (-pub_losses,            -priv_losses),
    "noise_mean":         (-pub_mean_noise,         -priv_mean_noise),
    "noise_std":          (-pub_std_noise,          -priv_std_noise),
    "base+noise_mean":    (normalize(base_pub) + normalize(-pub_mean_noise),
                           normalize(base_priv) + normalize(-priv_mean_noise)),
    "base+noise_std":     (normalize(base_pub) + normalize(-pub_std_noise),
                           normalize(base_priv) + normalize(-priv_std_noise)),
    "all_four":           (normalize(base_pub) + normalize(-pub_losses) +
                           normalize(-pub_mean_noise) + normalize(-pub_std_noise),
                           normalize(base_priv) + normalize(-priv_losses) +
                           normalize(-priv_mean_noise) + normalize(-priv_std_noise)),
    "base+std_heavy":     (normalize(base_pub) * 0.4 + normalize(-pub_std_noise) * 0.6,
                           normalize(base_priv) * 0.4 + normalize(-priv_std_noise) * 0.6),
}

best_tpr   = 0
best_name  = ""
best_priv  = None

for name, (pub_s, priv_s) in signals.items():
    tpr = eval_tpr(pub_membership, normalize(pub_s))
    marker = " ← BEST" if tpr > best_tpr else ""
    print(f"  {name:25s} {tpr:.4f}{marker}")
    if tpr > best_tpr:
        best_tpr  = tpr
        best_name = name
        best_priv = priv_s

print(f"\n✅ Best: {best_name} → {best_tpr:.4f}")

# ── Save and submit ───────────────────────────────────────────────────────
'''priv_final = normalize(best_priv)
print("\nSaving...")
df = pd.DataFrame({"id": [str(i) for i in priv_ids], "score": priv_final})
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved: {OUTPUT_CSV}")
print(df.head())

def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

parser = argparse.ArgumentParser()
args   = parser.parse_args()

if not OUTPUT_CSV.exists():
    die(f"File not found: {OUTPUT_CSV}")

print("\nSubmitting...")
try:
    with open(OUTPUT_CSV, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (OUTPUT_CSV.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}
    if resp.status_code == 413:
        die("Upload rejected.")
    resp.raise_for_status()
    print("✅ Submitted!")
    print("Server response:", body)
except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)'''