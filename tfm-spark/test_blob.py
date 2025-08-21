import os
from azure.storage.blob import BlobServiceClient

account_name = os.getenv("AZ_ACCOUNT_NAME")
sas_token = os.getenv("AZ_SAS_TOKEN")
container_raw = os.getenv("AZ_CONTAINER_RAW", "raw-images")

url = f"https://{account_name}.blob.core.windows.net"
bsc = BlobServiceClient(account_url=url, credential=sas_token)

# Listar blobs en el contenedor RAW
print(f"Listando blobs en '{container_raw}':")
container_client = bsc.get_container_client(container_raw)

count = 0
for blob in container_client.list_blobs(name_starts_with=os.getenv("RAW_PREFIX", "")):
    print("-", blob.name)
    count += 1
    if count >= 5:
        break

# Subir un archivo de prueba
print("\n⬆ Subiendo archivo de prueba...")
container_client.upload_blob("connection_test.txt", b"ok", overwrite=True)
print("✅ Subida completada.")
