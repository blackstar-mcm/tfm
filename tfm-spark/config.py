# config.py
import os
import argparse

class SparkJobConfig:
    def __init__(self):
        p = argparse.ArgumentParser("TFM - Preprocesado OOP (staging/dry-run)")
        p.add_argument("--limit", type=int, default=0, help="Procesar solo N blobs (0 = todos)")
        p.add_argument("--sample_frac", type=float, default=0.0, help="Fracción de muestreo (0 = sin muestreo)")
        p.add_argument("--dry_run", action="store_true", help="No subir a Azure; guardar en out_staging/")
        p.add_argument("--stage_prefix", default=os.getenv("PROC_PREFIX", "galaxies_processed/"),
                    help="Prefijo de salida: p.ej. galaxies_staging/")
        p.add_argument("--resize", type=int, default=256, help="Tamaño final (px)")
        args = p.parse_args()

        # Entorno
        self.account_name = os.getenv("AZ_ACCOUNT_NAME")
        self.sas_token = os.getenv("AZ_SAS_TOKEN")
        self.container_raw = os.getenv("AZ_CONTAINER_RAW", "raw-images")
        self.container_processed = os.getenv("AZ_CONTAINER_PROCESSED", "processed-images")
        self.raw_prefix = os.getenv("RAW_PREFIX", "")
        self.num_partitions = int(os.getenv("NUM_PARTITIONS", "8"))

        if not (self.account_name and self.sas_token):
            raise RuntimeError("Faltan AZ_ACCOUNT_NAME o AZ_SAS_TOKEN en el entorno")

        # CLI
        self.limit = args.limit
        self.sample_frac = args.sample_frac
        self.dry_run = args.dry_run
        self.stage_prefix = args.stage_prefix
        self.resize = args.resize

        # Constantes
        self.base_url = f"https://{self.account_name}.blob.core.windows.net"
