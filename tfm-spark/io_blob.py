# io_blob.py
import io
from typing import List
from azure.storage.blob import BlobServiceClient

class BlobIO:
    def __init__(self, base_url: str, sas_token: str, container_raw: str, container_processed: str):
        self.base_url = base_url
        self.sas_token = sas_token
        self.container_raw = container_raw
        self.container_processed = container_processed

        self._svc = BlobServiceClient(account_url=self.base_url, credential=self.sas_token)
        self._raw = self._svc.get_container_client(self.container_raw)
        self._proc = self._svc.get_container_client(self.container_processed)

    def list_images(self, prefix: str) -> List[str]:
        names = []
        for b in self._raw.list_blobs(name_starts_with=prefix):
            n = b.name
            if n.lower().endswith((".jpg", ".jpeg", ".png")):
                names.append(n)
        return names

    def download(self, blob_name: str) -> bytes:
        return self._raw.download_blob(blob_name, max_concurrency=1).readall()

    def upload_processed(self, out_key: str, data: bytes):
        self._proc.upload_blob(name=out_key, data=io.BytesIO(data), overwrite=True)
