import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TO_ID = {name: i for i, name in enumerate(LABELS)}

class LesionDataset(Dataset):
    def __init__(self, frame, image_dir, transform):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        image = Image.open(self.image_dir / f"{row.image_id}.jpg").convert("RGB")
        return self.transform(image), TO_ID[row.dx], row.image_id

def split_by_patient(df, seed):
    a = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    trainval_i, test_i = next(a.split(df, groups=df.patient_id))
    trainval, test = df.iloc[trainval_i], df.iloc[test_i]
    b = GroupShuffleSplit(n_splits=1, test_size=0.15/0.85, random_state=seed+1)
    train_i, val_i = next(b.split(trainval, groups=trainval.patient_id))
    train, val = trainval.iloc[train_i], trainval.iloc[val_i]
    assert set(train.patient_id).isdisjoint(val.patient_id)
    assert set(train.patient_id).isdisjoint(test.patient_id)
    assert set(val.patient_id).isdisjoint(test.patient_id)
    return train, val, test

def epoch(model, loader, loss_fn, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total, correct, count = 0.0, 0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return total / count, correct / count

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--epochs-head", type=int, default=5)
    p.add_argument("--epochs-finetune", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.metadata)
    needed = {"image_id", "dx", "patient_id"}
    if not needed.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(needed)}")
    df = df.dropna(subset=list(needed))
    df = df[df.dx.isin(LABELS)].copy()
    image_dir = Path(args.image_dir)
    df = df[df.image_id.map(lambda x: (image_dir / f"{x}.jpg").exists())]
    if df.empty: raise ValueError("No matching JPG images found; check paths and filenames.")
    train, val, test = split_by_patient(df, args.seed)

    weights = models.ResNet18_Weights.DEFAULT
    norm = weights.transforms()
    train_tf = transforms.Compose([transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
        transforms.ToTensor(), transforms.Normalize(norm.mean, norm.std)])
    eval_tf = transforms.Compose([transforms.Resize((224,224)),
        transforms.ToTensor(), transforms.Normalize(norm.mean, norm.std)])
    make = lambda part, tf: LesionDataset(part, image_dir, tf)
    train_dl = DataLoader(make(train, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(make(val, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_dl = DataLoader(make(test, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = train.dx.value_counts()
    cw = torch.tensor([len(train)/(len(LABELS)*max(counts.get(c,0),1)) for c in LABELS],
                      dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    model = models.resnet18(weights=weights)
    for param in model.parameters(): param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    model.to(device)

    best_loss = float("inf")
    checkpoint = out / "best_model.pth"
    for phase, epochs, lr in [("head", args.epochs_head, 1e-3),
                              ("fine_tune", args.epochs_finetune, 1e-4)]:
        if phase == "fine_tune":
            for name, param in model.named_parameters():
                if name.startswith("layer4.") or name.startswith("fc."):
                    param.requires_grad = True
        optimizer = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)
        for e in range(epochs):
            tr_loss, tr_acc = epoch(model, train_dl, loss_fn, optimizer, device)
            va_loss, va_acc = epoch(model, val_dl, loss_fn, None, device)
            print(f"{phase} {e+1}/{epochs}: train loss={tr_loss:.4f} acc={tr_acc:.4f}; val loss={va_loss:.4f} acc={va_acc:.4f}")
            if va_loss < best_loss:
                best_loss = va_loss
                torch.save({"model_state_dict": model.state_dict(), "labels": LABELS}, checkpoint)

    saved = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved["model_state_dict"]); model.eval()
    ys, ps, ids = [], [], []
    with torch.no_grad():
        for x, y, image_ids in test_dl:
            pred = model(x.to(device)).argmax(1).cpu().tolist()
            ys.extend(y.tolist()); ps.extend(pred); ids.extend(image_ids)
    report = classification_report(ys, ps, labels=list(range(7)), target_names=LABELS, zero_division=0)
    (out/"classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(ys, ps, labels=list(range(7)))
    fig, ax = plt.subplots(figsize=(8,7)); ax.imshow(cm)
    ax.set_xticks(range(7), LABELS, rotation=45); ax.set_yticks(range(7), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test confusion matrix")
    for i in range(7):
        for j in range(7): ax.text(j, i, str(cm[i,j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png", dpi=160); plt.close(fig)
    metrics = {"accuracy": float(accuracy_score(ys, ps)), "test_samples": len(ys)}
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"image_id":ids, "true_label":[LABELS[i] for i in ys],
                  "predicted_label":[LABELS[i] for i in ps]}).to_csv(out/"test_predictions.csv", index=False)
    print("Test metrics:", metrics)

if __name__ == "__main__":
    main()
