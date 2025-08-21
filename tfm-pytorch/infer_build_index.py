import os, glob, json
from pathlib import Path
from PIL import Image
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import faiss

DATA_DIR = os.getenv("DATA_DIR", "data/processed_prod")
OUT_DIR  = os.getenv("OUT_DIR", "out")
EMB_DIM  = int(os.getenv("EMB_DIM", "128"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "256"))
CKPT     = os.path.join(OUT_DIR, "siamese_best.pt")
BATCH    = int(os.getenv("BATCH_INF", "64"))
WORKERS  = int(os.getenv("WORKERS", "0"))

class Encoder(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        m = models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1,64,kernel_size=7,stride=2,padding=3,bias=False)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.proj = nn.Linear(512, emb_dim)
    def forward(self, x):
        f = self.backbone(x).flatten(1)
        z = nn.functional.normalize(self.proj(f), dim=1)
        return z

class ImgDS(Dataset):
    def __init__(self, files, img_size=256):
        self.files = files
        self.tf = transforms.Compose([transforms.Resize((img_size,img_size)),
                                    transforms.ToTensor()])
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        p = self.files[i]
        im = Image.open(p).convert("L")
        x  = self.tf(im)
        return x, p

def collect_files(root):
    root = Path(root)
    files = [str(p) for p in root.rglob("*.jpg")]
    files += [str(p) for p in root.rglob("*.JPG")]
    return sorted(files)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder(emb_dim=EMB_DIM).to(device)
    enc.load_state_dict(torch.load(CKPT, map_location=device))
    enc.eval()

    files = collect_files(DATA_DIR)
    assert len(files) > 0, f"Sin imágenes en {DATA_DIR}"
    ds = ImgDS(files, img_size=IMG_SIZE)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS)

    embs = []
    with torch.no_grad():
        for xb, _ in dl:
            xb = xb.to(device)
            z  = enc(xb).cpu().numpy().astype("float32")
            embs.append(z)
    embs = np.concatenate(embs, axis=0)

    # índice FAISS L2
    index = faiss.IndexFlatL2(EMB_DIM)
    index.add(embs)

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embs)
    with open(os.path.join(OUT_DIR, "files.json"), "w") as f:
        json.dump(files, f)
    faiss.write_index(index, os.path.join(OUT_DIR, "faiss.index"))
    print(f"Embeddings: {embs.shape} | index guardado en {OUT_DIR}")

if __name__ == "__main__":
    main()
