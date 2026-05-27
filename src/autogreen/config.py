from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    model_name_or_path: str = "hfl/chinese-macbert-base"
    num_main_labels: int = 3
    num_action_labels: int = 9
    dropout: float = 0.1


@dataclass
class DataConfig:
    max_length: int = 128
    text_col: str = "text"
    main_label_col: str = "main_label"
    mixed_col: str = "mixed_flag"
    action_cols: list[str] = field(default_factory=lambda: [
        "energy_saving",
        "emission_reduction",
        "clean_production",
        "green_rd",
        "green_supply_chain",
        "battery_recycling",
        "green_products_services",
        "environmental_compliance",
        "environmental_management_investment",
    ])


@dataclass
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lambda_mixed: float = 0.3
    lambda_action: float = 0.5
    grad_clip: float = 1.0
    save_best_metric: str = "macro_f1"


@dataclass
class ProjectConfig:
    project_name: str = "autogreen-macbert"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(dc_cls, values: dict[str, Any]):
    defaults = dc_cls()
    for k, v in values.items():
        if hasattr(defaults, k):
            setattr(defaults, k, v)
    return defaults


def load_config(path: str | Path) -> ProjectConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = ProjectConfig()
    cfg.project_name = raw.get("project_name", cfg.project_name)
    cfg.seed = raw.get("seed", cfg.seed)
    cfg.model = _merge_dataclass(ModelConfig, raw.get("model", {}))
    cfg.data = _merge_dataclass(DataConfig, raw.get("data", {}))
    cfg.training = _merge_dataclass(TrainingConfig, raw.get("training", {}))
    return cfg
