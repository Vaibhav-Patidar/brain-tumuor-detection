from google.colab import drive
drive.mount('/content/drive')

import os, copy, json, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import seaborn as sns
from tqdm import tqdm
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

TRAIN_DIR  = "/content/drive/MyDrive/Train Data2"
TEST_DIR   = "/content/drive/MyDrive/Test Data"
OUTPUT_DIR = "/content/outputs"
NUM_CLASSES   = 4
BATCH_SIZE    = 32
NUM_EPOCHS    = 25
LR            = 1e-4
IMG_SIZE      = 224
FREEZE_EPOCHS = 5
SEED          = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

train_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
])

eval_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

full_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_tfm)
class_names  = full_dataset.classes
print(f"Classes: {class_names}  |  Total: {len(full_dataset)}")

n_train = int(0.80 * len(full_dataset))
n_val   = len(full_dataset) - n_train

train_set, val_set = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED)
)
val_set.dataset = copy.deepcopy(full_dataset)
val_set.dataset.transform = eval_tfm

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
print(f"Train: {n_train}  Val: {n_val}")


model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, NUM_CLASSES),
)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_acc, best_weights = 0.0, None

for epoch in range(NUM_EPOCHS):
    if epoch == FREEZE_EPOCHS:
        for p in model.parameters():
            p.requires_grad = True
        for pg in optimizer.param_groups:
            pg["lr"] = 1e-5
        print("Backbone unfrozen.")

    model.train()
    tr_loss, tr_correct, tr_total = 0.0, 0, 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        tr_loss    += loss.item() * imgs.size(0)
        tr_correct += (out.argmax(1) == labels).sum().item()
        tr_total   += imgs.size(0)

    scheduler.step()

    model.eval()
    vl_loss, vl_correct, vl_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out  = model(imgs)
            loss = criterion(out, labels)
            vl_loss    += loss.item() * imgs.size(0)
            vl_correct += (out.argmax(1) == labels).sum().item()
            vl_total   += imgs.size(0)

    tr_acc = tr_correct / tr_total
    vl_acc = vl_correct / vl_total
    history["train_loss"].append(tr_loss / tr_total)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(vl_loss / vl_total)
    history["val_acc"].append(vl_acc)

    print(f"Epoch {epoch+1:02d}/{NUM_EPOCHS}  train_acc={tr_acc:.4f}  val_acc={vl_acc:.4f}")

    if vl_acc > best_acc:
        best_acc = vl_acc
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(best_weights, os.path.join(OUTPUT_DIR, "best_model.pth"))
        print(f"  ✔ Best saved (val_acc={best_acc:.4f})")

model.load_state_dict(best_weights)
json.dump(class_names, open(os.path.join(OUTPUT_DIR, "class_names.json"), "w"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (tr_k, vl_k), title in zip(axes,
    [("train_loss","val_loss"), ("train_acc","val_acc")], ["Loss", "Accuracy"]):
    ax.plot(history[tr_k], label="Train")
    ax.plot(history[vl_k], label="Val")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
plt.show()



class TestDataset(torch.utils.data.Dataset):
    def __init__(self, folder, transform):
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.paths = []
        for root, _, files in os.walk(folder):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in exts:
                    self.paths.append(os.path.join(root, f))
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.paths[i]

model.eval()
all_preds, all_labels, all_probs = [], [], []
inference_times = []


with torch.no_grad():
    for imgs, labels in tqdm(val_loader, desc="Val Evaluation"):
        imgs = imgs.to(DEVICE)
        t0 = time.time()
        out = model(imgs)
        inference_times.append((time.time() - t0) / imgs.size(0))
        probs = torch.softmax(out, dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

all_probs  = np.array(all_probs)
all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
report_str = classification_report(all_labels, all_preds, target_names=class_names)

overall_acc = report["accuracy"]
precision   = report["weighted avg"]["precision"]
recall      = report["weighted avg"]["recall"]
f1          = report["weighted avg"]["f1-score"]
per_class_acc = {cls: report[cls]["recall"] for cls in class_names}
avg_inference = np.mean(inference_times) * 1000  # ms

labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))
roc_auc = roc_auc_score(labels_bin, all_probs, multi_class='ovr', average='weighted')

print("\n" + "="*55)
print("           TABLE 1 — ALL METRICS (Val Set)")
print("="*55)
print(f"  1. Overall Accuracy     : {overall_acc:.4f} ({overall_acc*100:.2f}%)")
print(f"  2. Precision (weighted) : {precision:.4f}")
print(f"  3. Recall / Sensitivity : {recall:.4f}")
print(f"  4. F1-Score (weighted)  : {f1:.4f}")
print(f"  5. Per-Class Accuracy   :")
for cls, acc in per_class_acc.items():
    print(f"       {cls:<14}: {acc:.4f}")
print(f"  6. ROC-AUC (weighted)   : {roc_auc:.4f}")
print(f"  7. Confusion Matrix     : see confusion_matrix.png")
print(f"  8. Inference Time/Speed : {avg_inference:.2f} ms/image")
print("="*55)

metrics_dict = {
    "overall_accuracy": round(overall_acc, 4),
    "precision_weighted": round(precision, 4),
    "recall_weighted": round(recall, 4),
    "f1_weighted": round(f1, 4),
    "per_class_accuracy": {k: round(v, 4) for k, v in per_class_acc.items()},
    "roc_auc_weighted": round(roc_auc, 4),
    "inference_time_ms": round(avg_inference, 4),
}
json.dump(metrics_dict, open(os.path.join(OUTPUT_DIR, "metrics.json"), "w"), indent=2)

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix"); plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
for i, (cls, color) in enumerate(zip(class_names, colors)):
    fpr, tpr, _ = roc_curve(labels_bin[:, i], all_probs[:, i])
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC={auc(fpr,tpr):.3f})")
ax.plot([0,1],[0,1],'k--',lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-AUC Curves"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_auc.png"), dpi=150)
plt.show()



class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(lambda m, i, o: self.__setattr__('activations', o))
        target_layer.register_backward_hook(lambda m, gi, go: self.__setattr__('gradients', go[0]))

    def generate(self, img_tensor, class_idx=None):
        self.model.zero_grad()
        out = self.model(img_tensor)
        if class_idx is None:
            class_idx = out.argmax(1).item()
        out[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

gradcam = GradCAM(model, model.layer4[-1])

sample_imgs, sample_labels = next(iter(val_loader))
sample_imgs = sample_imgs[:4].to(DEVICE)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
denorm = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

for i in range(4):
    img_tensor = sample_imgs[i:i+1]
    cam, pred_idx = gradcam.generate(img_tensor)
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE)))

    orig = denorm(sample_imgs[i].cpu()).permute(1,2,0).numpy().clip(0,1)
    heatmap = cm_module = plt.get_cmap('jet')(cam_resized / 255.0)[:, :, :3]
    overlay = (0.5 * orig + 0.5 * heatmap).clip(0, 1)

    axes[0, i].imshow(orig)
    axes[0, i].set_title(f"True: {class_names[sample_labels[i]]}", fontsize=9)
    axes[0, i].axis('off')

    axes[1, i].imshow(overlay)
    axes[1, i].set_title(f"Pred: {class_names[pred_idx]}", fontsize=9)
    axes[1, i].axis('off')

plt.suptitle("Grad-CAM — Explainable AI", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "gradcam.png"), dpi=150)
plt.show()



if os.path.isdir(TEST_DIR):
    test_dataset = TestDataset(TEST_DIR, eval_tfm)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"\nFound {len(test_dataset)} test images.")

    results = []
    model.eval()
    with torch.no_grad():
        for imgs, paths in tqdm(test_loader, desc="Predicting Test Set"):
            t0 = time.time()
            out = model(imgs.to(DEVICE))
            elapsed = (time.time() - t0) / imgs.size(0) * 1000
            probs = torch.softmax(out, dim=1).cpu().numpy()
            for path, prob in zip(paths, probs):
                results.append({
                    "image_name":      os.path.basename(path),
                    "predicted_class": class_names[np.argmax(prob)],
                    "confidence":      round(float(prob.max()), 4),
                    "inference_ms":    round(elapsed, 3),
                    **{cls: round(float(p), 4) for cls, p in zip(class_names, prob)}
                })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False)
    print(f"Saved {len(df)} predictions → {OUTPUT_DIR}/predictions.csv")
    print(df["predicted_class"].value_counts())
else:
    print(f"Test dir not found at {TEST_DIR} — skipping predictions.")

print(f"\nAll outputs saved to {OUTPUT_DIR}/")
print("Files: best_model.pth, metrics.json, predictions.csv,")
print("       training_history.png, confusion_matrix.png, roc_auc.png, gradcam.png")