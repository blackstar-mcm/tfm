# train.py
import os, glob, random, math, json, argparse
from pathlib import Path
from PIL import Image
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm

# Hiperparámetros y configuración
DATA_DIR     = os.getenv("DATA_DIR", "data/processed_prod")
OUT_DIR      = os.getenv("OUT_DIR", "out")
EMB_DIM      = int(os.getenv("EMB_DIM", "128"))
BATCH        = int(os.getenv("BATCH", "34"))    
EPOCHS       = int(os.getenv("EPOCHS", "9"))        
LR           = float(os.getenv("LR", "3e-4"))        
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
IMG_SIZE     = int(os.getenv("IMG_SIZE", "256"))
WORKERS      = int(os.getenv("WORKERS", "2"))        
PATIENCE     = int(os.getenv("PATIENCE", "3"))
MARGIN       = float(os.getenv("MARGIN", "0.5"))

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


class PairDataset(Dataset):
    def __init__(self, files, img_size=256):
        self.files = files
        self.resize = transforms.Resize((img_size, img_size))
        self.tf = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def _load(self, path):
        im = Image.open(path).convert("L")
        im = self.resize(im)
        return self.tf(im)

    def __getitem__(self, idx):
        a_path = self.files[idx]
        a1 = self._load(a_path)
        a2 = self._load(a_path)
        neg_path = random.choice(self.files)
        while neg_path == a_path:
            neg_path = random.choice(self.files)
        b  = self._load(neg_path)
        return a1, a2, b

#  Modelo Siamesa
class Siamese(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        m = models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.proj = nn.Linear(512, emb_dim)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        z = nn.functional.normalize(self.proj(f), dim=1)
        return z

#  Pérdida contrastiva
def contrastive_loss(z1, z2, zn, margin=0.5):
    pos = 1 - (z1 * z2).sum(1)
    neg = torch.clamp((z1 * zn).sum(1) - margin, min=0)
    return pos.mean() + neg.mean()

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=str, default=None,
                    help="Ruta a checkpoint para reanudar")
    return ap.parse_args()

def main():
    args = parse_args()
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # Descubrir imágenes
    files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True))
    files += sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.JPG"), recursive=True))
    assert len(files) > 100, f"Pocos archivos ({len(files)}). ¿DATA_DIR correcto?"

    # split simple 80/20
    random.shuffle(files)
    n = len(files)
    train_files = files[:int(0.8*n)]
    val_files   = files[int(0.8*n):]

    train_ds = PairDataset(train_files, IMG_SIZE)
    val_ds   = PairDataset(val_files, IMG_SIZE)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                        num_workers=WORKERS, pin_memory=False)
    val_dl   = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                        num_workers=WORKERS, pin_memory=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = Siamese(emb_dim=EMB_DIM).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    start_ep = 1
    best = math.inf
    best_state = None

    # Reanudar si procede
    if args.resume and os.path.exists(args.resume):
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)
        print(f"[resume] Cargado checkpoint de {args.resume}")

    patience_left = PATIENCE

    for ep in range(start_ep, EPOCHS+1):
        # Entrenamiento 
        model.train()
        tr_loss = 0.0
        for a1, a2, b in tqdm(train_dl, desc=f"train {ep}/{EPOCHS}"):
            a1, a2, b = a1.to(device), a2.to(device), b.to(device)
            z1, z2, zn = model(a1), model(a2), model(b)
            loss = contrastive_loss(z1, z2, zn, margin=MARGIN)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_dl))

    # Validación del modelo
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for a1, a2, b in val_dl:
                a1, a2, b = a1.to(device), a2.to(device), b.to(device)
                z1, z2, zn = model(a1), model(a2), model(b)
                va_loss += contrastive_loss(z1, z2, zn, margin=MARGIN).item()
        va_loss /= max(1, len(val_dl))

        sched.step()
        print(f"[ep {ep}] train={tr_loss:.4f} | val={va_loss:.4f} | lr={sched.get_last_lr()[0]:.2e}")

        if va_loss < best:
            # Guardar mejor modelo
            best = va_loss
            patience_left = PATIENCE
            best_state = model.state_dict()
            torch.save(best_state, os.path.join(OUT_DIR, "siamese_best.pt"))
            with open(os.path.join(OUT_DIR, "train_meta.json"), "w") as f:
                json.dump({
                    "best_val_loss": float(best),
                    "epoch": ep,
                    "emb_dim": EMB_DIM,
                    "lr": LR,
                    "weight_decay": WEIGHT_DECAY,
                    "img_size": IMG_SIZE,
                    "batch": BATCH,
                    "margin": MARGIN
                }, f, indent=2)
            print("✓ guardado modelo (best)")
        else:
            # Paciencia para early stop
            patience_left -= 1
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "siamese_last.pt"))
            if patience_left <= 0:
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "siamese_earlystop.pt"))
                print(f"Early stop. Mejor val={best:.4f}")
                break

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "siamese_last.pt"))
    if best_state is not None:
        torch.save(best_state, os.path.join(OUT_DIR, "siamese_best.pt"))

if __name__ == "__main__":
    main()
