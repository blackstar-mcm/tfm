# preprocess.py
import io
import numpy as np
from PIL import Image, ImageOps
from typing import Tuple, Dict

class GalaxyPreprocessor:
    def __init__(self, size: int = 256):
        self.size = size

    def run(self, img_bytes: bytes) -> Tuple[bytes, Dict]:
        """
        Pipeline para similitud morfológica:
        - Escala de grises
        - Resize
        - Normalización [0,1]
        - Sustracción/estandarización de fondo (mediana)
        - Log-stretch suave
        - Checks de calidad (varianza)
        """
        with Image.open(io.BytesIO(img_bytes)) as im:
            im = ImageOps.grayscale(im)
            im = im.resize((self.size, self.size))

            arr = np.asarray(im).astype("float32")
            if arr.max() == arr.min():
                raise ValueError("Imagen constante (sin contraste).")

            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

            med = float(np.median(arr))
            arr = arr - med
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

            arr = np.log1p(arr * 100.0) / np.log1p(100.0)

            var = float(np.var(arr))
            if var < 1e-5:
                raise ValueError(f"Varianza muy baja ({var:.2e}).")

            out = (arr * 255.0).clip(0, 255).astype("uint8")
            out_img = Image.fromarray(out, mode="L")
            buf = io.BytesIO()
            out_img.save(buf, format="JPEG", quality=95)
            return buf.getvalue(), {"variance": var}
