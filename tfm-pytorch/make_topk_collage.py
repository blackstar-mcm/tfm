# make_topk_collage.py
import argparse, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import faiss

def draw_caption(im, text, pad=6):
    W,H = im.size
    band = 28
    out = Image.new("L", (W, H+band), color=255)
    out.paste(im, (0,0))
    d = ImageDraw.Draw(out)
    try: font = ImageFont.load_default()
    except: font = None
    d.text((pad, H+4), text, fill=0, font=font)
    return out

def grid_canvas(tiles, cols=3, gap=10):
    Wt, Ht = tiles[0].size
    n = len(tiles)
    rows = (n + cols - 1) // cols
    W = cols*Wt + (cols-1)*gap
    H = rows*Ht + (rows-1)*gap
    canvas = Image.new("L", (W,H), color=255)
    for i,t in enumerate(tiles):
        r, c = divmod(i, cols)
        x = c*(Wt+gap); y = r*(Ht+gap)
        canvas.paste(t, (x,y))
    return canvas

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, nargs="+", required=True, help="Índices de consulta")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--out_dir", default="out/topk_figs")
    ap.add_argument("--emb", default="out/embeddings.npy")
    ap.add_argument("--files", default="out/files.json")
    ap.add_argument("--index", default="out/faiss.index")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    emb = np.load(args.emb).astype("float32")
    files = json.load(open(args.files))
    index = faiss.read_index(args.index)

    for qi in args.queries:
        if not (0 <= qi < len(files)): 
            print(f"Saltando {qi}: fuera de rango"); 
            continue

        D,I = index.search(emb[qi:qi+1], args.k+1)
        nbrs, dists = I[0][1:], D[0][1:]
        # pareja
        q = Image.open(files[qi]).convert("L").resize((args.img_size,args.img_size))
        q = draw_caption(q, f"QUERY\n{os.path.basename(files[qi])}")
        t1 = Image.open(files[nbrs[0]]).convert("L").resize((args.img_size,args.img_size))
        t1 = draw_caption(t1, f"TOP-1 d={dists[0]:.3f}\n{os.path.basename(files[nbrs[0]])}")
        pair = grid_canvas([q, t1], cols=2, gap=10)
        pair.save(os.path.join(args.out_dir, f"pair_q{qi}.png"))

        # grid
        tiles = [q]
        for j,d in zip(nbrs[:args.k], dists[:args.k]):
            im = Image.open(files[j]).convert("L").resize((args.img_size,args.img_size))
            tiles.append(draw_caption(im, f"d={d:.3f}\n{os.path.basename(files[j])}"))
        grid = grid_canvas(tiles, cols=args.cols, gap=10)
        grid.save(os.path.join(args.out_dir, f"grid_q{qi}_k{args.k}.png"))

        print(f"✓ q={qi}: pair_ y grid_ generados.")

if __name__ == "__main__":
    main()
