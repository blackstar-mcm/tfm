# flow.py
import os, subprocess, sys
from pathlib import Path
from prefect import flow, task

ROOT = Path(__file__).resolve().parent

def run(cmd: str, cwd: Path = ROOT):
    print(f"[RUN] {cmd}")
    r = subprocess.run(cmd, shell=True, cwd=str(cwd))
    if r.returncode != 0:
        raise RuntimeError(f"Falló: {cmd}")


def run(cmd: str, cwd: str = None):
    print(f"[RUN] {cmd}")
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"Falló: {cmd}")

@task(name="download_raw")
def download_raw():
    # Rutas 
    nb_in  = r'C:\Users\Mich\OneDrive - Universidad Alfonso X el Sabio\Master\2_Cuatrimestre\TFM\explore.ipynb'
    nb_out = r'C:\Users\Mich\OneDrive - Universidad Alfonso X el Sabio\Master\2_Cuatrimestre\TFM\explore_executed.ipynb'

    # Si NO necesitas parámetros
    cmd = f'papermill "{nb_in}" "{nb_out}"'
    run(cmd)

    print("Datos RAW descargados.")



@task(name="train")
def train():

    cmd = (
        'docker run --rm --name tfm-pytorch_train '
        f' -v "{ROOT}:/work" --shm-size=2g tfm-pytorch:latest '
        ' bash -lc "python train.py"'
    )
    run(cmd)

@task(name="infer")
def infer():
    # Genera embeddings + FAISS
    cmd = (
        'docker run --rm --name tfm-pytorch_infer '
        f' -v "{ROOT}:/work" --shm-size=2g tfm-pytorch:latest '
        ' bash -lc "python infer_build_index.py"'
    )
    run(cmd)

@task(name="metrics_and_figs")
def metrics_and_figs():
    # Métricas + collages
    cmd = (
        'docker run --rm --name tfm-pytorch_eval '
        f' -v "{ROOT}:/work" --shm-size=2g tfm-pytorch:latest '
        ' bash -lc "'
        'python eval_nn_stats.py --k 5 --taus 0.25 0.3 0.35 0.4 0.5 && '
        'python eval_recall_curve.py --k 5 --taus 0.25 0.3 0.35 0.4 0.5 --out_csv out/precision_tau_k.csv && '
        'python query_demo_collage.py --queries 10 123 456 --k 6 --cols 3 --img_size 256 --out_dir out/topk_figs'
        '"'
    )
    run(cmd)

@task(name="upload_results")
def upload_results():
    
    sas = os.environ.get("AZ_SAS", "")
    if not sas.startswith("?sv="):
        print("upload_results: SAS no definido; noop")
        return
    cmd = (
        'powershell -Command "& '
        '$RUN=Get-Date -Format \\"yyyyMMdd_HHmm\\"; '
        '$ACC=\\"tfmgalaxias\\"; '
        f'$SRC=\\"{str(ROOT)}\\\\out\\"; '
        f'$SAS=\\"{sas}\\"; '
        '$DEST=\\"https://$ACC.blob.core.windows.net/ai-model/results_$RUN$SAS\\"; '
        '\\"C:\\Users\\Mich\\Downloads\\azcopy_windows_amd64_10.30.0\\azcopy_windows_amd64_10.30.0\\azcopy.exe\\" '
        ' copy \\"$SRC*\\" \\"$DEST\\" --recursive=true"'
    )
    run(cmd)

# Flujos Prefect

@flow(name="TFM-Galaxias-Pipeline")
def main_flow(
    run_download: bool = False,
    run_train: bool = False,
    run_infer: bool = True,
    run_metrics: bool = True,
    run_upload: bool = False,
):
    if run_download: download_raw()
    if run_train:    train()
    if run_infer:    infer()
    if run_metrics:  metrics_and_figs()
    if run_upload:   upload_results()

# Subflows especializados
@flow(name="TFM-Metrics-Only")
def metrics_flow():
    infer()
    metrics_and_figs()

if __name__ == "__main__":
    
    main_flow()
