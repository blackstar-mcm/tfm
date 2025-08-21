# Streamlit para explotación (galaxias gemelas) 
import os, json, io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

import streamlit as st

# FAISS (CPU)
try:
    import faiss
except Exception as e:
    st.error("No se pudo importar faiss. Instala faiss-cpu:  pip install faiss-cpu")
    st.stop()
    
# Configuración de directorios
ROOT = Path(__file__).resolve().parent
# Directorio de salida
BASE_OUT = Path(os.getenv("OUT_DIR", str(ROOT / "out")))

EMB_PATH   = BASE_OUT / "embeddings.npy"
FILES_JSON = BASE_OUT / "files.json"
INDEX_PATH = BASE_OUT / "faiss.index"
PREC_CSV   = BASE_OUT / "precision_tau_k.csv"
NN_JSON    = BASE_OUT / "nn_stats.json"
SAVE_DIR   = BASE_OUT / "figures_streamlit"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Cargas de datos y modelos
@st.cache_resource(show_spinner=False)
def load_index_and_meta():
    if not EMB_PATH.exists() or not FILES_JSON.exists() or not INDEX_PATH.exists():
        raise FileNotFoundError(
            "No se encuentra out/embeddings.npy, out/files.json o out/faiss.index. "
            "Ejecuta infer_build_index.py antes de abrir la app."
        )
    emb = np.load(EMB_PATH).astype("float32")
    files = json.loads(FILES_JSON.read_text(encoding="utf-8"))
    index = faiss.read_index(str(INDEX_PATH))
    return emb, files, index

@st.cache_data(show_spinner=False)
def load_metrics():
    df = None
    if PREC_CSV.exists():
        df = pd.read_csv(PREC_CSV)
    nn = None
    if NN_JSON.exists():
        nn = json.loads(NN_JSON.read_text(encoding="utf-8"))
    return df, nn

# Utilidades de imagen
def open_gray(path, size=None):
    im = Image.open(path).convert("L")
    if size is not None:
        im = ImageOps.fit(im, size, method=Image.LANCZOS)
    return im

def topk(index, emb, i, k=5):
    D, I = index.search(emb[i:i+1], k+1)
    nbrs, dists = I[0][1:], D[0][1:]
    return nbrs, dists

def make_grid_2x2(im00, im01, im10, im11):
    pad = 16
    bg = (22,22,22)
    w = im00.width
    h = im00.height
    W = w*2 + pad*3
    H = h*2 + pad*3
    canvas = Image.new("RGB", (W, H), color=bg)

    # posiciones
    x0, y0 = pad, pad
    x1, y1 = pad*2 + w, pad
    x2, y2 = pad, pad*2 + h
    x3, y3 = pad*2 + w, pad*2 + h

    canvas.paste(im00.convert("RGB"), (x0, y0))
    canvas.paste(im01.convert("RGB"), (x1, y1))
    canvas.paste(im10.convert("RGB"), (x2, y2))
    canvas.paste(im11.convert("RGB"), (x3, y3))

    draw = ImageDraw.Draw(canvas)
    # bordes
    for (x, y) in [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]:
        draw.rectangle([x-1, y-1, x+w, y+h], outline=(200,200,200), width=2)
    return canvas

#Instalar configuración de Streamlit
st.set_page_config(page_title="TFM – Gemelas (Streamlit)", layout="wide")
st.title("Detección de galaxias gemelas – Explotación")

# Panel lateral
with st.sidebar:
    st.header("Configuración")
    try:
        emb, files, index = load_index_and_meta()
    except Exception as e:
        st.error(str(e))
        st.stop()

    st.success(f"Embeddings: {emb.shape} | Imágenes: {len(files)}")

    k = st.slider(
        "k (para inspección)",
        min_value=4, max_value=12, value=6, step=1,
        help="Número de vecinos a recuperar. Se usa k≥4 para poder mostrar Query + Top-3 en el collage."
    )
    img_size = st.select_slider("Tamaño visual", options=[128, 192, 224, 256, 320, 384], value=256)

    mode = st.radio("Modo de selección de query", options=["Por índice (0..N-1)", "Por ruta contiene..."], index=0)

    # Entrada de query
    if mode == "Por índice (0..N-1)":
        i = st.number_input("Índice de query", min_value=0, max_value=len(files)-1, value=0, step=1)
        query_idx = int(i)
    else:
        substring = st.text_input("Buscar en rutas (ej. galaxy_0123_):", value="")
        candidates = [p for p in files if substring in p] if substring else files[:50]
        choice = st.selectbox("Selecciona query", options=candidates, index=0)
        query_idx = files.index(choice)

    st.markdown("---")
    st.subheader("Clasificación gemelas (umbral)")
    tau = st.slider("Umbral τ (distancia L2)", 0.0, 1.5, 0.60, 0.01)
    st.caption("Predicción: top-1 es 'gemela' si d ≤ τ")

# Contenido principal
left, right = st.columns([1,1])

# Mostrar query + top-k 
nbrs, dists = topk(index, emb, query_idx, k=max(4, k))
query_path = files[query_idx]
q = open_gray(query_path, size=(img_size, img_size))
top1 = open_gray(files[nbrs[0]], size=(img_size, img_size))
decision = "Es Gemela" if dists[0] <= tau else "No es gemela"

with left:
    st.subheader("Query")
    st.image(q, caption=query_path, use_container_width=True)

with right:
    st.subheader(f"Top-1 (d={dists[0]:.4f}) → {decision}")
    st.image(top1, caption=files[nbrs[0]], use_container_width=True)

st.markdown("---")
st.subheader("Collage (4 imágenes: Query + Top-3)")
if len(nbrs) < 3:
    st.warning(f"Solo hay {len(nbrs)} vecino(s) disponibles para la query {query_idx}. Sube k o revisa el índice.")
else:
    # top-3 vecinos en el resto
    top_imgs = [open_gray(files[j], size=(img_size, img_size)) for j in nbrs[:3]]

    # Construye 2x2
    coll4 = make_grid_2x2(q, top_imgs[0], top_imgs[1], top_imgs[2])

    # Caption tolerante (por si luego cambias la lógica)
    dist_str = ", ".join([f"d{i+1}={d:.4f}" for i, d in enumerate(dists[:3])])  # CHANGE
    caption_txt = f"Query + Top-3  —  τ={tau:.2f} | {dist_str}"

    buf = io.BytesIO()
    coll4.save(buf, format="PNG")
    st.image(buf.getvalue(), caption=caption_txt, use_container_width=True)

    if st.button("Guardar collage (4) en out/figures_streamlit"):
        fname = SAVE_DIR / (
            f"collage4_query{query_idx:05d}_"
            + "_".join([f"d{i+1}_{dists[i]:.4f}" for i in range(min(3, len(dists)))])
            + f"_tau{tau:.2f}.png"
        )
        coll4.save(fname)
        st.success(f"Guardado: {fname}")

st.markdown("---")
with st.expander("Ver top-k", expanded=False):
    df = pd.DataFrame({
        "rank": np.arange(1, len(nbrs)+1),
        "idx": nbrs,
        "dist": dists,
        "file": [files[j] for j in nbrs]
    })
    st.dataframe(df, use_container_width=True)

# Métricas
st.markdown("# Métricas")
df_prec, nn = load_metrics()
cols = st.columns(2)


with cols[0]:
    if df_prec is not None and not df_prec.empty:
        st.caption("precision_tau_k.csv")
        st.dataframe(df_prec, use_container_width=True)
    else:
        st.info("No encontré out/precision_tau_k.csv")

with cols[1]:
    if nn is not None:
        st.caption("nn_stats.json")
        st.json(nn)
    else:
        st.info("No encontré out/nn_stats.json")

st.markdown("---")
st.write("Distancia FAISS ≈ L2 en el espacio de embeddings. Si d ≤ τ ⇒ ‘gemelas’")
