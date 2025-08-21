# eval_nn_stats.py
import argparse, json, numpy as np, faiss
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="out/embeddings.npy")
    ap.add_argument("--files", default="out/files.json")
    ap.add_argument("--index", default="out/faiss.index")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.2,0.3,0.4,0.5,0.6])
    ap.add_argument("--out_json", default="out/metrics.json")
    args = ap.parse_args()

    emb = np.load(args.emb).astype("float32")
    files = json.load(open(args.files))
    index = faiss.read_index(args.index)

    # k+1 para incluir el self-match en col 0
    D, I = index.search(emb, args.k+1)
    D = D[:,1:]   # sin self
    I = I[:,1:]

    # Precision@k para varios τ
    results = {}
    for tau in args.taus:
        hits = (D <= tau).sum(axis=1) / args.k
        results[f"precision@{args.k}_tau={tau}"] = {
            "mean": float(hits.mean()),
            "q25":  float(np.percentile(hits, 25)),
            "q50":  float(np.percentile(hits, 50)),
            "q75":  float(np.percentile(hits, 75))
        }

    # Resumen de distancias (sin self)
    flatD = D.flatten()
    dist_stats = {
        "mean": float(flatD.mean()),
        "std":  float(flatD.std()),
        "q25":  float(np.percentile(flatD, 25)),
        "q50":  float(np.percentile(flatD, 50)),
        "q75":  float(np.percentile(flatD, 75))
    }

    out = {"n": len(files), "k": args.k, "dist_stats": dist_stats, "precision": results}
    Path("out").mkdir(exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
