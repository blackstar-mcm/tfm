# job.py
import os, csv, time
from typing import List, Dict, Iterable
from pyspark.sql import SparkSession
from config import SparkJobConfig
from io_blob import BlobIO
from preprocess import GalaxyPreprocessor

class SparkPreprocessJob:
    def __init__(self, cfg: SparkJobConfig):
        self.cfg = cfg
        self.io = BlobIO(
            base_url=cfg.base_url,
            sas_token=cfg.sas_token,
            container_raw=cfg.container_raw,
            container_processed=cfg.container_processed,
        )
        self.proc = GalaxyPreprocessor(size=cfg.resize)

    def _select_inputs(self, blobs: List[str]) -> List[str]:
        sel = blobs
        if self.cfg.sample_frac > 0:
            k = max(1, int(len(sel) * self.cfg.sample_frac))
            sel = sel[:k]
        if self.cfg.limit > 0:
            sel = sel[:self.cfg.limit]
        return sel

    def _target_key(self, source_name: str) -> str:
        target = source_name
        if self.cfg.raw_prefix and source_name.startswith(self.cfg.raw_prefix):
            target = source_name[len(self.cfg.raw_prefix):]
        return (self.cfg.stage_prefix + target).lstrip("/")

    def _process_partition(self, it: Iterable[str]):
        io_local = BlobIO(
            base_url=self.cfg.base_url,
            sas_token=self.cfg.sas_token,
            container_raw=self.cfg.container_raw,
            container_processed=self.cfg.container_processed,
        )
        proc_local = GalaxyPreprocessor(size=self.cfg.resize)

        results = []
        if self.cfg.dry_run:
            os.makedirs("out_staging", exist_ok=True)

        for name in it:
            status, reason, out_path, var = "OK", "", None, None
            try:
                raw = io_local.download(name)
                out_bytes, meta = proc_local.run(raw)
                var = meta.get("variance")

                out_key = self._target_key(name)
                if self.cfg.dry_run:
                    local_path = os.path.join("out_staging", os.path.basename(out_key))
                    with open(local_path, "wb") as f:
                        f.write(out_bytes)
                    out_path = local_path
                else:
                    io_local.upload_processed(out_key, out_bytes)
                    out_path = out_key

            except Exception as e:
                status, reason = "ERROR", str(e)

            results.append({
                "input_blob": name,
                "output": out_path,
                "status": status,
                "reason": reason,
                "variance": var
            })
        return results

    @staticmethod
    def _write_manifest(rows: List[Dict], tag: str):
        ts = int(time.time())
        name = f"manifest_{tag}_{ts}.csv"
        with open(name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["input_blob","output","status","reason","variance"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"Manifiesto escrito: {name}")

    def run(self):
        spark = SparkSession.builder.appName("TFM-OOP-Preprocess").getOrCreate()

        blobs = self.io.list_images(self.cfg.raw_prefix)
        inputs = self._select_inputs(blobs)
        print(f"Total en RAW: {len(blobs)} | A procesar: {len(inputs)} "
            f"| dry_run={self.cfg.dry_run} | stage_prefix='{self.cfg.stage_prefix}'")

        parts = min(self.cfg.num_partitions, max(1, len(inputs)))
        rdd = spark.sparkContext.parallelize(inputs, parts)

        res = rdd.mapPartitions(self._process_partition).collect()

        ok = sum(1 for r in res if r["status"] == "OK")
        err = len(res) - ok
        print(f"OK: {ok} | ERROR: {err}")

        tag = "dryrun" if self.cfg.dry_run else "stage"
        self._write_manifest(res, tag)
        spark.stop()
