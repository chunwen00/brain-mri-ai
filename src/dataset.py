"""
腦部 MRI 影像的資料集載入與前處理模組。

本檔案負責：
  - 載入 Kaggle 腦瘤 MRI 資料集
  - 定義 PyTorch Dataset
  - 建立 DataLoader
  - 劃分訓練集與驗證集
  - 影像縮放至 224x224
  - 使用 torchvision 進行資料增強
"""

from __future__ import annotations  # 啟用延遲型別註解（Python 3.7+ 相容）

from pathlib import Path  # 用於跨平台路徑處理
from typing import Callable, Optional, Tuple  # 型別提示：可呼叫物件、可選值、元組

import torch  # PyTorch 核心函式庫
from PIL import Image  # 影像讀取與格式轉換
from torch.utils.data import DataLoader, Dataset, Subset, random_split  # 資料載入相關工具
from torchvision import transforms  # 影像轉換與增強
from torchvision.datasets import ImageFolder  # 依資料夾類別自動載入影像

# Kaggle 腦瘤 MRI 資料集常見的四個類別名稱
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")

# ImageNet 預訓練模型的標準化參數（適用於 224x224 遷移學習）
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # RGB 三通道均值
IMAGENET_STD = (0.229, 0.224, 0.225)   # RGB 三通道標準差

# 支援的影像副檔名集合
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resolve_data_dir(data_root: str | Path) -> Path:
    """
    解析並回傳包含類別子資料夾的實際資料路徑。

    支援常見的腦瘤 MRI 資料夾結構：
      - data/Training/
      - data/train/
      - data/（類別資料夾直接位於根目錄下）
    """
    root = Path(data_root)  # 將輸入路徑轉為 Path 物件
    if not root.exists():  # 檢查根目錄是否存在
        raise FileNotFoundError(f"Data directory not found: {root}")  # 不存在則拋出錯誤

    # 依序嘗試常見的資料夾名稱
    for candidate in (root / "Training", root / "train", root):
        if candidate.is_dir() and _has_class_subfolders(candidate):  # 確認為有效類別結構
            return candidate  # 回傳找到的有效路徑

    # 所有候選路徑皆無效時拋出錯誤
    raise FileNotFoundError(
        f"No valid Brain Tumor MRI folder structure found under {root}. "
        "Expected class subfolders (e.g. glioma/, meningioma/, notumor/, pituitary/)."
    )


def _has_class_subfolders(path: Path) -> bool:
    """檢查路徑下是否含有至少一個含影像檔的類別子資料夾。"""
    return any(
        child.is_dir() and any(child.glob(f"*{ext}") for ext in IMAGE_EXTENSIONS)  # 子資料夾內有影像
        for child in path.iterdir()  # 遍歷目錄下所有項目
    )


def get_transforms(
    image_size: int = 224,
    augment: bool = False,
) -> transforms.Compose:
    """
    建立 torchvision 影像轉換管線。

    參數：
        image_size: 輸出影像邊長（預設 224）
        augment: True 為訓練增強模式，False 為驗證模式（僅縮放與標準化）
    """
    if augment:  # 訓練集：啟用資料增強
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),  # 縮放至指定尺寸
                transforms.RandomHorizontalFlip(p=0.5),     # 隨機水平翻轉（機率 50%）
                transforms.RandomVerticalFlip(p=0.5),       # 隨機垂直翻轉（機率 50%）
                transforms.RandomRotation(degrees=15),      # 隨機旋轉 ±15 度
                transforms.RandomAffine(                     # 隨機仿射變換
                    degrees=0,
                    translate=(0.05, 0.05),                 # 平移最多 5%
                    scale=(0.95, 1.05),                     # 縮放 95%～105%
                ),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 亮度與對比微調
                transforms.ToTensor(),                       # 轉為 Tensor，數值範圍 [0, 1]
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),  # ImageNet 標準化
            ]
        )

    # 驗證集：僅縮放與標準化，不做隨機增強
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),  # 縮放至指定尺寸
            transforms.ToTensor(),                       # 轉為 Tensor
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),  # 標準化
        ]
    )


class BrainTumorMRIDataset(Dataset):
    """
    腦瘤 MRI 分類任務的 PyTorch Dataset。

    預期資料結構與 torchvision ImageFolder 相容（每個類別一個子資料夾）。
    """

    def __init__(
        self,
        data_root: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.data_dir = resolve_data_dir(data_root)          # 解析實際資料目錄
        self.transform = transform                          # 儲存影像轉換函式（可為 None）
        self._imagefolder = ImageFolder(root=str(self.data_dir))  # 以 ImageFolder 掃描類別與路徑
        self.samples = self._imagefolder.samples            # [(影像路徑, 標籤索引), ...]
        self.classes = self._imagefolder.classes            # 類別名稱列表
        self.class_to_idx = self._imagefolder.class_to_idx  # 類別名稱 → 索引對照表

    def __len__(self) -> int:
        """回傳資料集樣本總數。"""
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """依索引載入單筆樣本，回傳 (影像 Tensor, 標籤)。"""
        image_path, label = self.samples[index]             # 取得影像路徑與標籤
        image = Image.open(image_path).convert("RGB")       # 讀取影像並轉為 RGB 三通道

        if self.transform is not None:                      # 若有設定轉換管線
            image = self.transform(image)                   # 套用縮放、增強、標準化等

        return image, label                                 # 回傳處理後的影像與標籤

    @property
    def num_classes(self) -> int:
        """回傳類別數量。"""
        return len(self.classes)


def split_dataset(
    dataset: Dataset,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[Subset, Subset]:
    """
    將資料集隨機劃分為訓練集與驗證集。

    參數：
        dataset: 完整資料集
        val_ratio: 驗證集佔比（預設 20%）
        seed: 隨機種子，確保結果可重現
  """
    if not 0.0 < val_ratio < 1.0:  # 驗證比例必須在 0 與 1 之間
        raise ValueError("val_ratio must be between 0 and 1.")

    total_size = len(dataset)           # 資料集總樣本數
    val_size = int(total_size * val_ratio)   # 驗證集樣本數
    train_size = total_size - val_size       # 訓練集樣本數（剩餘部分）

    generator = torch.Generator().manual_seed(seed)  # 設定隨機種子產生器
    train_subset, val_subset = random_split(         # 隨機劃分資料集
        dataset,
        lengths=[train_size, val_size],                # 指定各子集大小
        generator=generator,                           # 使用固定種子
    )
    return train_subset, val_subset  # 回傳訓練與驗證子集


def create_dataloaders(
    data_root: str | Path,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    image_size: int = 224,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, BrainTumorMRIDataset]:
    """
    建立訓練與驗證 DataLoader（訓練集啟用資料增強）。

    回傳：
        train_loader: 訓練資料載入器
        val_loader: 驗證資料載入器
        full_dataset: 完整資料集（含類別資訊）
    """
    full_dataset = BrainTumorMRIDataset(data_root=data_root, transform=None)  # 載入完整資料集
    train_subset, val_subset = split_dataset(                                 # 劃分訓練/驗證子集
        full_dataset, val_ratio=val_ratio, seed=seed
    )

    train_transform = get_transforms(image_size=image_size, augment=True)   # 訓練集轉換（含增強）
    val_transform = get_transforms(image_size=image_size, augment=False)    # 驗證集轉換（無增強）

    train_dataset = _TransformSubset(train_subset, train_transform)  # 包裝訓練子集與轉換
    val_dataset = _TransformSubset(val_subset, val_transform)        # 包裝驗證子集與轉換

    if pin_memory is None:                              # 未指定時自動判斷
        pin_memory = torch.cuda.is_available()          # GPU 可用時啟用 pin_memory 加速傳輸

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,      # 每批樣本數
        shuffle=True,               # 訓練時打亂順序
        num_workers=num_workers,    # 資料載入工作程序數
        pin_memory=pin_memory,      # 是否將資料固定於記憶體（加速 GPU 傳輸）
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,      # 每批樣本數
        shuffle=False,              # 驗證時不打亂順序
        num_workers=num_workers,    # 資料載入工作程序數
        pin_memory=pin_memory,      # 是否固定記憶體
    )

    return train_loader, val_loader, full_dataset  # 回傳兩個 DataLoader 與完整資料集


class _TransformSubset(Dataset):
    """
    內部輔助類別：對 Subset 中的樣本套用指定的 transform。

    用於在 train/val 劃分後，分別套用不同的轉換管線。
    """

    def __init__(self, subset: Subset, transform: Callable) -> None:
        self.subset = subset            # 訓練或驗證子集
        self.transform = transform      # 對應的影像轉換管線
        self.dataset = subset.dataset   # 原始完整資料集（用於讀取 samples）

    def __len__(self) -> int:
        """回傳子集樣本數。"""
        return len(self.subset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """載入子集中第 index 筆樣本並套用 transform。"""
        image_path, label = self.dataset.samples[self.subset.indices[index]]  # 透過子集索引對應原始路徑
        image = Image.open(image_path).convert("RGB")   # 讀取並轉為 RGB
        image = self.transform(image)                   # 套用轉換管線
        return image, label                             # 回傳影像 Tensor 與標籤


def print_dataset_info(
    data_root: str | Path,
    batch_size: int = 16,
    val_ratio: float = 0.2,
    image_size: int = 224,
    num_samples: int = 5,
) -> None:
    """
    印出資料集摘要，供測試與除錯使用。

    參數：
        data_root: 資料根目錄
        batch_size: DataLoader 批次大小
        val_ratio: 驗證集比例
        image_size: 影像尺寸
        num_samples: 要印出的前幾筆樣本數量
    """
    dataset = BrainTumorMRIDataset(data_root=data_root, transform=None)  # 載入完整資料集
    train_subset, val_subset = split_dataset(dataset, val_ratio=val_ratio)  # 劃分訓練/驗證

    print("=" * 50)
    print("資料集測試摘要")
    print("=" * 50)
    print(f"資料目錄: {dataset.data_dir}")
    print(f"類別數量: {dataset.num_classes}")
    print(f"類別名稱: {dataset.classes}")
    print(f"總樣本數: {len(dataset)}")
    print(f"訓練集: {len(train_subset)} 筆")
    print(f"驗證集: {len(val_subset)} 筆")
    print()

    # 統計每個類別的樣本數
    print("各類別樣本數:")
    class_counts = {name: 0 for name in dataset.classes}
    for _, label_idx in dataset.samples:
        class_counts[dataset.classes[label_idx]] += 1
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")
    print()

    # 印出前幾筆樣本的路徑與標籤
    print(f"前 {num_samples} 筆樣本:")
    for i in range(min(num_samples, len(dataset))):
        path, label_idx = dataset.samples[i]
        print(f"  [{i}] 標籤={dataset.classes[label_idx]} ({label_idx})")
        print(f"       路徑={path}")
    print()

    # 測試 DataLoader 與 tensor 形狀
    train_loader, val_loader, _ = create_dataloaders(
        data_root=data_root,
        batch_size=batch_size,
        val_ratio=val_ratio,
        image_size=image_size,
    )
    images, labels = next(iter(train_loader))  # 取一個訓練批次

    print("DataLoader 測試:")
    print(f"  訓練批次數: {len(train_loader)}")
    print(f"  驗證批次數: {len(val_loader)}")
    print(f"  批次影像形狀: {images.shape}")  # [B, 3, 224, 224]
    print(f"  批次標籤: {labels.tolist()}")
    print("=" * 50)


if __name__ == "__main__":
    # 直接執行此檔案時的簡易測試區塊
    project_root = Path(__file__).resolve().parents[1]  # 取得專案根目錄（src 的上層）
    default_data_root = project_root / "data"           # 預設資料路徑：brain-mri-ai/data/

    if not default_data_root.exists():  # 資料目錄不存在時提示使用者
        print(f"請將 Brain Tumor MRI 資料集放到: {default_data_root}")
        print("預期結構: data/Training/<類別名稱>/*.jpg")
        print("例如: data/Training/glioma/、data/Training/meningioma/ ...")
    else:
        print_dataset_info(data_root=default_data_root)  # 印出完整資料集測試摘要
