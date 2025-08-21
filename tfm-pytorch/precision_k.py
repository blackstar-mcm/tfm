import argparse, json, numpy as np, faiss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.6, help="Umbral de distancia L2 (embeddings normalizados)")
    ap.add_argument("--emb", default="out/embeddings.npy")
    ap.add_argument("--files", default="out/files.json")
    ap.add_argument("--index", default="out/faiss.index")
    args = ap.parse_args()

    emb = np.load(args.emb).astype("float32")
    files = json.load(open(args.files))
    index = faiss.read_index(args.index)

    D, I = index.search(emb, args.k+1)
    D = D[:,1:]
    hits = (D <= args.tau).sum(axis=1)
    prec = hits / args.k

    print(f"Precision@{args.k} (tau={args.tau}) media: {prec.mean():.3f}")
    q = np.percentile(prec, [25,50,75])
    print("Cuartiles:", [round(x,3) for x in q])

if __name__ == "__main__":
    main()
