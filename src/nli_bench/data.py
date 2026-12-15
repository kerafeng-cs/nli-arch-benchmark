"""Nạp GLUE (RTE, QNLI, MNLI), tách dev nội bộ, lấy tập con và tokenize.

Quy ước chia dữ liệu (giống nhau cho mọi mô hình):
    train gốc  ->  train (phần còn lại)  +  dev nội bộ (dev_fraction, seed cố định)
    validation chính thức của GLUE  ->  "test" của nhóm (GLUE giấu nhãn test thật)

Index của dev nội bộ và các tập con được ghi ra `splits/` ở lần chạy đầu tiên,
các lần sau chỉ đọc lại, nên mọi mô hình dùng đúng cùng một cách chia.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nli_bench.common import read_json, resolve, write_json

HUB_ID = "nyu-mll/glue"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    text_keys: tuple[str, str]
    label_names: tuple[str, ...]
    # tên test của nhóm -> tên split trong GLUE
    tests: dict[str, str] = field(default_factory=dict)

    @property
    def num_labels(self) -> int:
        return len(self.label_names)


TASKS: dict[str, TaskSpec] = {
    "rte": TaskSpec(
        "rte",
        ("sentence1", "sentence2"),
        ("entailment", "not_entailment"),
        {"test": "validation"},
    ),
    "qnli": TaskSpec(
        "qnli",
        ("question", "sentence"),
        ("entailment", "not_entailment"),
        {"test": "validation"},
    ),
    "mnli": TaskSpec(
        "mnli",
        ("premise", "hypothesis"),
        ("entailment", "neutral", "contradiction"),
        {"test_m": "validation_matched", "test_mm": "validation_mismatched"},
    ),
}


def local_glue_dir(task: str, common: dict[str, Any]) -> Path:
    return resolve(common.get("data_dir", "data")) / "glue" / task


def load_raw(task: str, common: dict[str, Any]):
    """Ưu tiên bản đã tải về `data/glue/<task>`; không có thì tải thẳng từ Hub."""
    from datasets import load_dataset, load_from_disk

    local = local_glue_dir(task, common)
    if (local / "dataset_dict.json").exists():
        return load_from_disk(str(local))
    print(f"[data] Không thấy {local}, tải {HUB_ID}/{task} từ Hugging Face Hub")
    return load_dataset(HUB_ID, task)


def splits_dir(common: dict[str, Any]) -> Path:
    return resolve(common.get("splits_dir", "splits"))


def internal_dev_indices(task: str, n_train: int, common: dict[str, Any]) -> list[int]:
    path = splits_dir(common) / f"{task}_dev.json"
    if path.exists():
        saved = read_json(path)
        if saved["n_train"] != n_train:
            raise ValueError(
                f"{path} được tạo cho train {saved['n_train']} mẫu, nhưng train hiện có {n_train} mẫu. "
                "Dataset đã đổi? Xoá file này nếu chắc chắn muốn chia lại."
            )
        return saved["dev_idx"]

    fraction = float(common["dev_fraction"][task])
    seed = int(common["split_seed"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_train)
    k = int(round(fraction * n_train))
    dev_idx = sorted(int(i) for i in perm[:k])
    write_json(
        path,
        {"task": task, "n_train": n_train, "seed": seed, "fraction": fraction, "dev_idx": dev_idx},
    )
    print(f"[data] Đã tạo {path} ({k} mẫu dev nội bộ)")
    return dev_idx


def subset_indices(task: str, pool: list[int], k: int, seed: int, common: dict[str, Any]) -> list[int]:
    """Chọn k phần tử cố định từ pool. Tên file ghi cả k và kích thước pool để không lẫn."""
    path = splits_dir(common) / f"{task}_train_subset_{k}_of_{len(pool)}.json"
    if path.exists():
        return read_json(path)["idx"]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.asarray(pool), size=k, replace=False)
    idx = sorted(int(i) for i in chosen)
    write_json(path, {"task": task, "k": k, "pool_size": len(pool), "seed": seed, "idx": idx})
    print(f"[data] Đã tạo {path}")
    return idx


def train_pool(task: str, n_train: int, common: dict[str, Any], extra_subset: int | None = None) -> tuple[list[int], list[int]]:
    """Trả về (train_idx, dev_idx) theo đúng quy ước chia của project."""
    dev_idx = internal_dev_indices(task, n_train, common)
    dev_set = set(dev_idx)
    pool = [i for i in range(n_train) if i not in dev_set]

    seed = int(common["split_seed"])
    global_subset = common.get("mnli_train_subset") if task == "mnli" else None
    if global_subset and int(global_subset) < len(pool):
        pool = subset_indices(task, pool, int(global_subset), seed + 1, common)
    if extra_subset and int(extra_subset) < len(pool):
        pool = subset_indices(task, pool, int(extra_subset), seed + 2, common)
    return pool, dev_idx


@dataclass
class TaskData:
    spec: TaskSpec
    train: Any
    dev: Any
    tests: dict[str, Any]


def load_task(task: str, common: dict[str, Any], extra_subset: int | None = None) -> TaskData:
    spec = TASKS[task]
    raw = load_raw(task, common)
    train_full = raw["train"]
    train_idx, dev_idx = train_pool(task, len(train_full), common, extra_subset)
    tests = {name: raw[split] for name, split in spec.tests.items()}
    return TaskData(spec, train_full.select(train_idx), train_full.select(dev_idx), tests)


def tokenize_dataset(ds, spec: TaskSpec, tokenizer, max_len: int, desc: str = ""):
    """Tokenize cặp câu (cắt ở max_len, chưa pad), chỉ giữ các cột mô hình nhận cộng với `label`.

    Việc pad làm ở data collator (xem make_collator), nên cache không phải lưu hàng trăm token pad mỗi mẫu.
    """
    k1, k2 = spec.text_keys

    def encode(batch):
        return tokenizer(batch[k1], batch[k2], truncation=True, max_length=max_len)

    out = ds.map(encode, batched=True, desc=f"tokenize {desc}".strip())
    keep = set(tokenizer.model_input_names) | {"label"}
    drop = [c for c in out.column_names if c not in keep]
    return out.remove_columns(drop)


def tokenize_task(td: TaskData, tokenizer, max_len: int, include_tests: bool = True) -> dict[str, Any]:
    out = {
        "train": tokenize_dataset(td.train, td.spec, tokenizer, max_len, "train"),
        "dev": tokenize_dataset(td.dev, td.spec, tokenizer, max_len, "dev"),
    }
    if include_tests:
        for name, ds in td.tests.items():
            out[name] = tokenize_dataset(ds, td.spec, tokenizer, max_len, name)
    return out


def make_collator(tokenizer, max_len: int, pad_to_max_length: bool):
    """Pad động theo batch, hoặc pad cố định max_len (FNet: không có attention mask nên phải pad 512 như lúc pretrain)."""
    from transformers import DataCollatorWithPadding

    if pad_to_max_length:
        return DataCollatorWithPadding(tokenizer, padding="max_length", max_length=max_len)
    return DataCollatorWithPadding(tokenizer)
