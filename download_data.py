"""
下載 Kaggle Brain Tumor MRI 資料集至 data/ 目錄。

使用前請先設定 Kaggle API：
  1. 登入 https://www.kaggle.com/
  2. 前往 Account → API → Create New Token（下載 kaggle.json）
  3. 將 kaggle.json 放到：
       Windows: %USERPROFILE%\\.kaggle\\kaggle.json
       Linux/Mac: ~/.kaggle/kaggle.json

執行方式：
    python download_data.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset"
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"


def check_kaggle_credentials() -> bool:
    """檢查 Kaggle API 憑證是否存在。"""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def is_dataset_ready(data_dir: Path) -> bool:
    """檢查 Training 目錄與四個類別資料夾是否已存在。"""
    training_dir = data_dir / "Training"
    if not training_dir.is_dir():
        return False
    expected_classes = {"glioma", "meningioma", "notumor", "pituitary"}
    existing = {p.name for p in training_dir.iterdir() if p.is_dir()}
    return expected_classes.issubset(existing)


def download_dataset(data_dir: Path) -> None:
    """使用 Kaggle CLI 下載並解壓縮資料集。"""
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "找不到 kaggle 指令。請先安裝：pip install kaggle"
        )

    if not check_kaggle_credentials():
        raise RuntimeError(
            "找不到 Kaggle API 憑證。\n"
            f"請將 kaggle.json 放到：{Path.home() / '.kaggle' / 'kaggle.json'}"
        )

    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在下載資料集：{KAGGLE_DATASET}")
    print(f"目標目錄：{data_dir}")
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            KAGGLE_DATASET,
            "-p",
            str(data_dir),
            "--unzip",
        ],
        check=True,
    )


def main() -> None:
    if is_dataset_ready(DATA_DIR):
        print("資料集已存在，無需重新下載。")
        print(f"路徑：{DATA_DIR / 'Training'}")
        return

    try:
        download_dataset(DATA_DIR)
    except subprocess.CalledProcessError as exc:
        print(f"下載失敗（結束碼 {exc.returncode}）", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    if is_dataset_ready(DATA_DIR):
        print("下載完成！")
        print(f"訓練資料：{DATA_DIR / 'Training'}")
        print(f"測試資料：{DATA_DIR / 'Testing'}")
        print("\n可執行以下指令測試：")
        print("  python src/dataset.py")
    else:
        print("下載完成，但資料夾結構不符合預期，請手動檢查 data/ 目錄。", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
