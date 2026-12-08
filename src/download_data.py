import kagglehub
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "data" / "raw"

kagglehub.dataset_download(
    "kartik2112/fraud-detection/versions/1",
    output_dir=str(path)
)

print("Download concluído!")