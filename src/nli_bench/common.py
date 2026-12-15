"""Tiện ích dùng chung: đường dẫn, đọc config, ghi JSON, thông tin môi trường.

Module này KHÔNG import torch ở mức module, để `force_single_gpu()` có thể
đặt biến môi trường trước khi torch được nạp.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

# Mọi đường dẫn tương đối trong config được hiểu là tương đối với thư mục gốc repo.
# Mặc định là thư mục hiện tại (chạy `uv run ...` từ gốc repo).
ROOT = Path(os.environ.get("NLI_BENCH_ROOT", Path.cwd())).resolve()

COMMON_CONFIG = "configs/common.yaml"

# Các khoá phải là số thực. PyYAML đọc "2e-5" (không có dấu chấm) thành chuỗi,
# nên ép kiểu lại ở đây cho chắc.
FLOAT_KEYS = {
    "lr",
    "warmup_ratio",
    "weight_decay",
    "adam_epsilon",
    "distill_lambda",
    "expert_dropout",
    "epochs",
}

MODEL_ORDER = ["bert", "deberta", "fnet", "moebert"]
TASK_ORDER = ["rte", "qnli", "mnli"]


def force_single_gpu() -> None:
    """Chỉ dùng 1 GPU để thời gian và batch size giữa các mô hình so sánh được.

    Trên Kaggle (2×T4), Trainer sẽ tự dùng DataParallel nếu thấy 2 GPU,
    làm đổi batch hiệu dụng và thời gian đo. Ghi đè bằng cách tự đặt
    CUDA_VISIBLE_DEVICES trước khi chạy nếu thật sự muốn.
    """
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _coerce_floats(node: Any) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in FLOAT_KEYS and v is not None and not isinstance(v, (dict, list)):
                out[k] = float(v)
            elif k == "lr_grid" and v is not None:
                out[k] = [float(x) for x in v]
            else:
                out[k] = _coerce_floats(v)
        return out
    if isinstance(node, list):
        return [_coerce_floats(x) for x in node]
    return node


def load_config(path: str | Path) -> dict[str, Any]:
    """Đọc config của một cặp (model, task) và gắn thêm configs/common.yaml vào khoá `common`."""
    cfg = _coerce_floats(load_yaml(path))
    common_path = resolve(COMMON_CONFIG)
    cfg["common"] = load_yaml(common_path) if common_path.exists() else {}
    cfg["config_path"] = str(path)
    return cfg


def runs_dir(common: dict[str, Any]) -> Path:
    return resolve(common.get("runs_dir", "runs"))


def results_dir(common: dict[str, Any]) -> Path:
    return resolve(common.get("results_dir", "results"))


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_yaml(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def env_info() -> dict[str, Any]:
    """Thông tin phần cứng và phiên bản thư viện, ghi kèm mỗi lần chạy."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_mem_gb"] = round(props.total_memory / 1024**3, 1)
    except ImportError:
        pass
    for lib in ("transformers", "datasets", "accelerate"):
        try:
            module = __import__(lib)
            info[lib] = module.__version__
        except ImportError:
            pass
    return info
