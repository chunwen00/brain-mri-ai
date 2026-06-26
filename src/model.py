"""
腦部 MRI 分析的模型架構定義模組。

本檔案負責：
  - 使用 torchvision ResNet50 進行遷移學習
  - 支援凍結（freeze）骨幹網路參數
  - 輸出四類腦瘤分類：Glioma、Meningioma、Pituitary、Normal
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

# 模型輸出的四個類別（對外顯示名稱）
OUTPUT_CLASSES: Tuple[str, ...] = ("Glioma", "Meningioma", "Pituitary", "Normal")

# 資料集資料夾名稱 → 輸出類別名稱對照（Kaggle 資料集使用 notumor 代表 Normal）
FOLDER_TO_OUTPUT_CLASS: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "notumor": "Normal",
}

NUM_CLASSES = len(OUTPUT_CLASSES)


def build_resnet50(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    建立 ResNet50 遷移學習模型。

    參數：
        num_classes: 輸出類別數（預設 4）
        pretrained: 是否載入 ImageNet 預訓練權重
        freeze_backbone: 是否凍結骨幹網路（僅訓練最後全連接層）

    回傳：
        已替換分類頭的 ResNet50 模型
    """
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        freeze_backbone_layers(model)

    return model


def freeze_backbone_layers(model: nn.Module) -> None:
    """凍結 ResNet50 骨幹網路參數，僅保留 fc 分類層可訓練。"""
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = False


def unfreeze_backbone_layers(model: nn.Module) -> None:
    """解除骨幹網路凍結，使所有參數皆可訓練（微調整個模型）。"""
    for param in model.parameters():
        param.requires_grad = True


def get_trainable_params(model: nn.Module) -> int:
    """回傳目前可訓練參數數量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_class(logits: torch.Tensor) -> Tuple[torch.Tensor, list[str]]:
    """
    將模型 logits 轉為預測類別索引與類別名稱。

    參數：
        logits: 形狀 [batch_size, num_classes] 的輸出

    回傳：
        predicted_indices: 每筆樣本的預測類別索引
        predicted_names: 每筆樣本的預測類別名稱
    """
    predicted_indices = torch.argmax(logits, dim=1)
    predicted_names = [OUTPUT_CLASSES[idx] for idx in predicted_indices.tolist()]
    return predicted_indices, predicted_names


class BrainTumorResNet50(nn.Module):
    """
    腦瘤 MRI 分類模型封裝（ResNet50 + 遷移學習）。

    屬性：
        classes: 輸出類別名稱
        num_classes: 類別數量
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.classes = OUTPUT_CLASSES[:num_classes]
        self.num_classes = num_classes
        self.backbone = build_resnet50(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """凍結骨幹網路。"""
        freeze_backbone_layers(self.backbone)

    def unfreeze_backbone(self) -> None:
        """解除骨幹凍結。"""
        unfreeze_backbone_layers(self.backbone)

    @property
    def trainable_params(self) -> int:
        return get_trainable_params(self.backbone)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 50)
    print("模型測試")
    print("=" * 50)
    print(f"輸出類別: {OUTPUT_CLASSES}")
    print(f"裝置: {device}")
    print()

    frozen_model = BrainTumorResNet50(pretrained=True, freeze_backbone=True).to(device)
    print("【凍結骨幹】")
    print(f"  可訓練參數: {frozen_model.trainable_params:,}")

    full_model = BrainTumorResNet50(pretrained=True, freeze_backbone=False).to(device)
    print("【全模型微調】")
    print(f"  可訓練參數: {full_model.trainable_params:,}")
    print()

    dummy_input = torch.randn(4, 3, 224, 224, device=device)
    with torch.no_grad():
        logits = frozen_model(dummy_input)

    indices, names = predict_class(logits)
    print(f"輸入形狀: {dummy_input.shape}")
    print(f"輸出 logits 形狀: {logits.shape}")
    print(f"預測類別: {names}")
    print(f"預測索引: {indices.tolist()}")
    print("=" * 50)
