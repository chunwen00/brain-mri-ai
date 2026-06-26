"""
腦部 MRI 模型的訓練腳本模組。

本檔案負責：
  - 使用 CrossEntropyLoss 與 AdamW 優化器進行訓練
  - 混合精度訓練（Mixed Precision）加速 GPU 運算
  - Early Stopping 防止過擬合
  - Learning Rate Scheduler 動態調整學習率
  - 儲存最佳模型至 outputs/best_model.pth
"""

from __future__ import annotations

import argparse  # 命令列參數解析
import sys  # 系統路徑設定
import time  # 計算訓練耗時
from dataclasses import dataclass  # 訓練設定資料類別
from pathlib import Path  # 路徑處理
from typing import Dict, Tuple

import torch  # PyTorch 核心
import torch.nn as nn  # 神經網路模組與損失函數
from torch.optim import AdamW  # AdamW 優化器
from torch.optim.lr_scheduler import ReduceLROnPlateau  # 依驗證指標調整學習率
from torch.utils.data import DataLoader  # 資料載入器型別提示

# 將 src/ 加入模組搜尋路徑，支援 python src/train.py 執行方式
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from dataset import create_dataloaders  # noqa: E402  資料集與 DataLoader
from model import BrainTumorResNet50, OUTPUT_CLASSES  # noqa: E402  模型定義


@dataclass
class TrainConfig:
    """訓練超參數設定。"""

    data_root: Path = PROJECT_ROOT / "data"  # 資料根目錄
    output_dir: Path = PROJECT_ROOT / "outputs"  # 輸出目錄
    batch_size: int = 32  # 每批樣本數
    val_ratio: float = 0.2  # 驗證集比例
    image_size: int = 224  # 輸入影像尺寸
    num_workers: int = 0  # DataLoader 工作程序數（Windows 建議 0）
    epochs: int = 20  # 最大訓練輪數
    learning_rate: float = 1e-4  # 初始學習率
    weight_decay: float = 1e-4  # AdamW 權重衰減（L2 正則化）
    patience: int = 5  # Early Stopping 耐心值（驗證準確率未提升的容忍輪數）
    pretrained: bool = True  # 是否使用 ImageNet 預訓練權重
    freeze_backbone: bool = False  # 是否凍結 ResNet50 骨幹
    seed: int = 42  # 隨機種子


def set_seed(seed: int) -> None:
    """設定隨機種子，使訓練結果可重現。"""
    torch.manual_seed(seed)  # CPU 隨機種子
    if torch.cuda.is_available():  # GPU 可用時
        torch.cuda.manual_seed_all(seed)  # 所有 GPU 隨機種子


def get_device() -> torch.device:
    """自動選擇 CUDA GPU 或 CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    train: bool,
) -> Tuple[float, float]:
    """
    執行一個 epoch 的訓練或驗證。

    參數：
        model: 分類模型
        loader: 資料載入器
        criterion: 損失函數（CrossEntropyLoss）
        optimizer: 優化器（驗證時為 None）
        device: 運算裝置
        scaler: 混合精度梯度縮放器
        train: True 為訓練模式，False 為驗證模式

    回傳：
        avg_loss: 平均損失
        accuracy: 分類準確率（0～1）
    """
    if train:  # 訓練模式
        model.train()  # 啟用 Dropout、BatchNorm 訓練行為
    else:  # 驗證模式
        model.eval()  # 關閉 Dropout、BatchNorm 使用統計量

    total_loss = 0.0  # 累計損失
    correct = 0  # 預測正確樣本數
    total = 0  # 總樣本數
    device_type = device.type  # 'cuda' 或 'cpu'
    use_amp = device_type == "cuda"  # GPU 時啟用混合精度

    for images, labels in loader:  # 逐批次迭代
        images = images.to(device, non_blocking=True)  # 影像移至裝置
        labels = labels.to(device, non_blocking=True)  # 標籤移至裝置

        if train:  # 訓練時清零梯度
            optimizer.zero_grad(set_to_none=True)

        # 混合精度前向傳播
        with torch.amp.autocast(device_type=device_type, enabled=use_amp):
            logits = model(images)  # 模型輸出 logits
            loss = criterion(logits, labels)  # 計算交叉熵損失

        if train:  # 訓練：反向傳播與參數更新
            scaler.scale(loss).backward()  # 縮放損失後反向傳播
            scaler.step(optimizer)  # 更新參數
            scaler.update()  # 調整縮放因子
        else:  # 驗證：僅累計指標，不更新參數
            pass

        batch_size = labels.size(0)  # 當前批次大小
        total_loss += loss.item() * batch_size  # 加權累計損失
        preds = torch.argmax(logits, dim=1)  # 取得預測類別索引
        correct += (preds == labels).sum().item()  # 累計正確預測數
        total += batch_size  # 累計樣本數

    avg_loss = total_loss / total if total > 0 else 0.0  # 計算平均損失
    accuracy = correct / total if total > 0 else 0.0  # 計算準確率
    return avg_loss, accuracy


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    best_val_acc: float,
    class_names: Tuple[str, ...],
) -> None:
    """
    儲存模型檢查點。

    參數：
        path: 儲存路徑（outputs/best_model.pth）
        model: 訓練中的模型
        optimizer: 優化器（供恢復訓練使用）
        scheduler: 學習率排程器
        epoch: 目前輪數
        best_val_acc: 目前最佳驗證準確率
        class_names: 類別名稱列表
    """
    path.parent.mkdir(parents=True, exist_ok=True)  # 確保輸出目錄存在
    checkpoint = {
        "epoch": epoch,  # 訓練輪數
        "model_state_dict": model.state_dict(),  # 模型權重
        "optimizer_state_dict": optimizer.state_dict(),  # 優化器狀態
        "scheduler_state_dict": scheduler.state_dict(),  # 排程器狀態
        "best_val_acc": best_val_acc,  # 最佳驗證準確率
        "class_names": list(class_names),  # 輸出類別名稱
        "output_classes": list(OUTPUT_CLASSES),  # 模型對外類別名稱
    }
    torch.save(checkpoint, path)  # 序列化儲存


class EarlyStopping:
    """Early Stopping：驗證準確率長期未提升時提前停止訓練。"""

    def __init__(self, patience: int = 5) -> None:
        self.patience = patience  # 容忍輪數
        self.counter = 0  # 未提升計數器
        self.best_score = 0.0  # 歷史最佳驗證準確率
        self.should_stop = False  # 是否應停止訓練

    def step(self, val_accuracy: float) -> bool:
        """
        更新 Early Stopping 狀態。

        參數：
            val_accuracy: 本輪驗證準確率

        回傳：
            True 表示本輪創下新的最佳紀錄
        """
        if val_accuracy > self.best_score:  # 驗證準確率有提升
            self.best_score = val_accuracy  # 更新最佳分數
            self.counter = 0  # 重置計數器
            return True  # 標記為新的最佳模型

        self.counter += 1  # 未提升，計數加一
        if self.counter >= self.patience:  # 超過耐心值
            self.should_stop = True  # 觸發停止
        return False  # 非最佳輪次


def train_model(config: TrainConfig) -> Dict[str, float]:
    """
    完整訓練流程主函式。

    回傳：
        包含最佳驗證準確率等資訊的字典
    """
    set_seed(config.seed)  # 設定隨機種子
    device = get_device()  # 取得運算裝置
    config.output_dir.mkdir(parents=True, exist_ok=True)  # 建立輸出目錄
    best_model_path = config.output_dir / "best_model.pth"  # 最佳模型儲存路徑

    print("=" * 60, flush=True)
    print("腦瘤 MRI 分類模型訓練", flush=True)
    print("=" * 60, flush=True)
    print(f"裝置: {device}", flush=True)
    print(f"資料路徑: {config.data_root}", flush=True)
    print(f"輸出目錄: {config.output_dir}", flush=True)
    print(f"輸出類別: {OUTPUT_CLASSES}", flush=True)
    print(flush=True)

    # 建立 DataLoader
    train_loader, val_loader, full_dataset = create_dataloaders(
        data_root=config.data_root,
        batch_size=config.batch_size,
        val_ratio=config.val_ratio,
        image_size=config.image_size,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    print(f"訓練樣本: {len(train_loader.dataset)}，驗證樣本: {len(val_loader.dataset)}", flush=True)
    print(f"資料集類別: {full_dataset.classes}", flush=True)
    print(flush=True)

    # 建立模型
    model = BrainTumorResNet50(
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone,
    ).to(device)

    # 損失函數：多分類交叉熵
    criterion = nn.CrossEntropyLoss()

    # 優化器：AdamW（僅優化 requires_grad=True 的參數）
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # 學習率排程器：驗證損失停滯時降低學習率
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",  # 監控指標越小越好（驗證損失）
        factor=0.5,  # 學習率乘以 0.5
        patience=2,  # 2 輪未改善則調降
    )

    # 混合精度梯度縮放器
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # Early Stopping 追蹤器
    early_stopping = EarlyStopping(patience=config.patience)

    best_val_acc = 0.0  # 記錄最佳驗證準確率
    start_time = time.time()  # 訓練開始時間

    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>9} | {'Val Acc':>8} | {'LR':>10}", flush=True)
    print("-" * 60, flush=True)

    for epoch in range(1, config.epochs + 1):  # 逐輪訓練
        # 訓練一個 epoch
        train_loss, train_acc = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            train=True,
        )

        # 驗證一個 epoch
        val_loss, val_acc = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            scaler=scaler,
            train=False,
        )

        # 依驗證損失調整學習率
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]  # 取得目前學習率

        # 印出本輪訓練指標
        print(
            f"{epoch:>6} | "
            f"{train_loss:>11.4f} | "
            f"{train_acc * 100:>9.2f}% | "
            f"{val_loss:>9.4f} | "
            f"{val_acc * 100:>7.2f}% | "
            f"{current_lr:>10.2e}",
            flush=True,
        )

        # Early Stopping 與最佳模型儲存
        is_best = early_stopping.step(val_acc)  # 檢查是否為最佳輪次
        if is_best:  # 驗證準確率創新高
            best_val_acc = val_acc  # 更新最佳準確率
            save_checkpoint(  # 儲存模型檢查點
                path=best_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_acc=best_val_acc,
                class_names=tuple(full_dataset.classes),
            )
            print(f"         -> 已儲存最佳模型至 {best_model_path}（Val Acc: {best_val_acc * 100:.2f}%）")

        if early_stopping.should_stop:  # Early Stopping 觸發
            print(f"\nEarly Stopping：連續 {config.patience} 輪驗證準確率未提升，提前結束訓練。")
            break  # 跳出訓練迴圈

    elapsed = time.time() - start_time  # 計算總耗時

    print("-" * 60)
    print(f"訓練完成，耗時 {elapsed / 60:.1f} 分鐘")
    print(f"最佳驗證準確率: {best_val_acc * 100:.2f}%")
    print(f"最佳模型路徑: {best_model_path}")
    print("=" * 60)

    return {
        "best_val_acc": best_val_acc,
        "best_model_path": str(best_model_path),
        "elapsed_seconds": elapsed,
    }


def parse_args() -> TrainConfig:
    """解析命令列參數並建立 TrainConfig。"""
    parser = argparse.ArgumentParser(description="訓練腦瘤 MRI 分類模型")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data", help="資料根目錄")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs", help="輸出目錄")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    parser.add_argument("--epochs", type=int, default=20, help="最大訓練輪數")
    parser.add_argument("--lr", type=float, default=1e-4, help="學習率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="權重衰減")
    parser.add_argument("--patience", type=int, default=5, help="Early Stopping 耐心值")
    parser.add_argument("--freeze-backbone", action="store_true", help="凍結 ResNet50 骨幹網路")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 工作程序數")
    args = parser.parse_args()

    return TrainConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        freeze_backbone=args.freeze_backbone,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    config = parse_args()  # 解析命令列參數
    train_model(config)  # 開始訓練
