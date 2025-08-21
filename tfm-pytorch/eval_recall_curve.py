# eval_recall_curve.py
import argparse, json, numpy as np, faiss, csv
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="out/embeddings.npy")
    ap.add_argument("--files", default="out/files.json")
    ap.add_argument("--index", default="out/faiss.index")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6])
    ap.add_argument("--out_csv", default="out/precision_tau_k.csv")
    ap.add_argument("--out_json", default="out/precision_tau_k.json")
    args = ap.parse_args()

    emb = np.load(args.emb).astype("float32")
    files = json.load(open(args.files))
    index = faiss.read_index(args.index)

    D, I = index.search(emb, args.k+1)
    D = D[:,1:]

    rows = []
    out = {}
    for tau in args.taus:
        hits = (D <= tau).sum(axis=1) / args.k
        mean = float(hits.mean())
        q25  = float(np.percentile(hits, 25))
        q50  = float(np.percentile(hits, 50))
        q75  = float(np.percentile(hits, 75))
        rows.append({"tau": tau, "precision@k_mean": mean, "q25": q25, "q50": q50, "q75": q75})
        out[str(tau)] = {"mean": mean, "q25": q25, "q50": q50, "q75": q75}

    Path("out").mkdir(exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tau","precision@k_mean","q25","q50","q75"])
        w.writeheader()
        for r in rows: w.writerow(r)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(f"OK -> {args.out_csv} y {args.out_json}")

if __name__ == "__main__":
    main()
