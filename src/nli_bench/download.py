"""Tải checkpoint pretrained và dữ liệu GLUE về đúng thư mục của repo.

    uv run nli-download                    # 3 checkpoint + RTE, QNLI, MNLI
    uv run nli-download --with-genre       # thêm MultiNLI gốc để phân tích lỗi theo thể loại
    uv run nli-download --skip-models      # chỉ tải dữ liệu

Kết quả:
    models/bert-base-uncased/   models/deberta-base/   models/fnet-base/
    data/glue/{rte,qnli,mnli}/  (định dạng datasets.save_to_disk)
    data/multi_nli_validation_matched/  (khi --with-genre)

MoEBERT không có checkpoint để tải: nó được dựng từ BERT-base đã fine-tune (Phase 4).
"""

from __future__ import annotations

import argparse
import subprocess

from nli_bench.common import load_yaml, resolve

MODELS = {
    "bert": ("bert-base-uncased", "models/bert-base-uncased"),
    "deberta": ("microsoft/deberta-base", "models/deberta-base"),
    "fnet": ("google/fnet-base", "models/fnet-base"),
}
TASKS = ("rte", "qnli", "mnli")
MOEBERT_REPO = "https://github.com/SimiaoZuo/MoEBERT"


def download_model(repo_id: str, local_dir: str) -> None:
    from huggingface_hub import HfApi, snapshot_download

    files = HfApi().list_repo_files(repo_id)
    # Chỉ lấy một file trọng số PyTorch, bỏ qua bản TF / Flax / ONNX / CoreML
    weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    top_level = [f for f in files if "/" not in f]
    allow = [weight] + [
        f
        for f in top_level
        if f.endswith((".json", ".txt", ".model")) and not f.startswith(("flax_", "tf_", "rust_"))
    ]
    print(f"[download] {repo_id} -> {local_dir}: {allow}")
    snapshot_download(repo_id=repo_id, local_dir=str(resolve(local_dir)), allow_patterns=allow)


def download_glue(task: str, data_dir: str) -> None:
    from datasets import load_dataset

    out = resolve(data_dir) / "glue" / task
    if (out / "dataset_dict.json").exists():
        print(f"[download] Đã có {out}")
        return
    print(f"[download] nyu-mll/glue/{task} -> {out}")
    ds = load_dataset("nyu-mll/glue", task)
    ds.save_to_disk(str(out))
    print({k: len(v) for k, v in ds.items()})


def download_genre(data_dir: str) -> None:
    from datasets import load_dataset

    out = resolve(data_dir) / "multi_nli_validation_matched"
    if (out / "dataset_info.json").exists():
        print(f"[download] Đã có {out}")
        return
    print(f"[download] nyu-mll/multi_nli (validation_matched, có cột genre) -> {out}")
    ds = load_dataset("nyu-mll/multi_nli", split="validation_matched")
    ds.save_to_disk(str(out))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Tải checkpoint và dữ liệu.")
    p.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--skip-models", action="store_true")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--with-genre", action="store_true", help="tải MultiNLI gốc để có cột genre")
    p.add_argument("--with-moebert-repo", action="store_true", help="git clone repo MoEBERT gốc vào third_party/ để tham khảo")
    args = p.parse_args(argv)

    common_path = resolve("configs/common.yaml")
    common = load_yaml(common_path) if common_path.exists() else {}
    data_dir = common.get("data_dir", "data")

    if not args.skip_models:
        for m in args.models:
            repo_id, local_dir = MODELS[m]
            download_model(repo_id, local_dir)
    if not args.skip_data:
        for t in args.tasks:
            download_glue(t, data_dir)
    if args.with_genre:
        download_genre(data_dir)
    if args.with_moebert_repo:
        target = resolve("third_party/MoEBERT")
        if target.exists():
            print(f"[download] Đã có {target}")
        else:
            subprocess.run(["git", "clone", "--depth", "1", MOEBERT_REPO, str(target)], check=True)
    print("[download] Xong.")


if __name__ == "__main__":
    main()
