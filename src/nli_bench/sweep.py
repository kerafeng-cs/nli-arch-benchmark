"""Chạy trọn một cặp (model, task): dò LR nếu cần, rồi chạy đủ các seed trong config.

    uv run nli-sweep --config configs/fnet_rte.yaml
    uv run nli-sweep --config configs/bert_mnli.yaml --seeds 11

- Nếu train.lr để trống: chạy lr_grid với seed 11, chấm trên dev nội bộ (không đụng test),
  chọn LR tốt nhất, ghi results/lr_search/<model>_<task>.csv.
- Mỗi seed chạy trong một tiến trình riêng để GPU được giải phóng sạch giữa các lần chạy.
- Run nào đã có metrics.json thì bỏ qua, nên Colab/Kaggle bị ngắt giữa chừng thì chạy lại lệnh cũ là được.
- Nếu đặt biến môi trường NLI_DEADLINE (unix timestamp), sweep ước lượng thời gian run kế tiếp
  (theo các run đã xong của cùng config) và dừng sớm với mã thoát 3 nếu không kịp. Notebook Kaggle dùng
  cơ chế này để không vượt giới hạn 12 giờ (vượt là mất toàn bộ output của phiên).
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from nli_bench.common import load_config, read_json, results_dir, runs_dir, write_json

LR_SEARCH_SEED = 11
DEADLINE_EXIT_CODE = 3


class DeadlineReached(Exception):
    pass


class Budget:
    """Theo dõi hạn chót (NLI_DEADLINE) và ước lượng thời gian một run từ các run trước của cùng config."""

    def __init__(self, known_durations: list[float]):
        value = os.environ.get("NLI_DEADLINE")
        self.deadline = float(value) if value else None
        self.estimate = max(known_durations) if known_durations else None

    def check(self, what: str) -> None:
        if self.deadline is None:
            return
        left = self.deadline - time.time()
        need = (self.estimate or 0.0) * 1.15 + 60.0
        if left < need:
            raise DeadlineReached(
                f"[sweep] Còn {left / 60:.0f} phút trước hạn NLI_DEADLINE, không đủ cho {what} "
                f"(ước lượng {need / 60:.0f} phút). Dừng để kịp lưu kết quả; chạy lại lệnh sẽ làm tiếp."
            )

    def record(self, seconds: float) -> None:
        self.estimate = max(self.estimate or 0.0, seconds)


def _known_durations(run_root: Path) -> list[float]:
    out = []
    for path in run_root.glob("**/metrics.json"):
        m = read_json(path)
        t = m.get("wall_time_s") or (m.get("train_runtime_s") or 0) * 1.2
        if t:
            out.append(float(t))
    return out


def _train_cmd(config: str, seed: int, lr: float, extra: list[str]) -> list[str]:
    return [sys.executable, "-m", "nli_bench.train", "--config", config, "--seed", str(seed), "--lr", repr(lr), *extra]


def _run(cmd: list[str], budget: Budget, what: str, done: bool) -> None:
    if done:
        print(f"[sweep] Bỏ qua {what}: đã xong")
        return
    budget.check(what)
    print("[sweep] $", " ".join(cmd[2:]), flush=True)
    t0 = time.time()
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"[sweep] Lệnh lỗi (mã {result.returncode}), dừng sweep.")
    budget.record(time.time() - t0)


def lr_search(cfg: dict[str, Any], config_path: str, force: bool, budget: Budget) -> float:
    common = cfg["common"]
    name, task = cfg["model"]["name"], cfg["task"]
    out_dir = results_dir(common) / "lr_search"
    best_file = out_dir / f"{name}_{task}_best.json"
    if best_file.exists() and not force:
        best = read_json(best_file)["best_lr"]
        print(f"[sweep] Dùng LR đã dò: {best} ({best_file})")
        return float(best)

    tcfg = cfg["train"]
    grid = tcfg.get("lr_grid") or []
    if not grid:
        raise SystemExit(f"{config_path}: train.lr trống nhưng không có train.lr_grid")
    search = cfg.get("lr_search") or {}
    rows = []
    for lr in grid:
        run_dir = runs_dir(common) / name / task / "lrsearch" / f"lr_{lr:g}"
        extra = ["--dev-only", "--run-dir", str(run_dir)]
        if search.get("train_subset"):
            extra += ["--train-subset", str(int(search["train_subset"]))]
        if search.get("epochs"):
            extra += ["--epochs", str(search["epochs"])]
        if force:
            extra.append("--force")
        done = (run_dir / "metrics.json").exists() and not force
        _run(_train_cmd(config_path, LR_SEARCH_SEED, lr, extra), budget, f"dò LR {lr:g}", done)
        m = read_json(run_dir / "metrics.json")
        rows.append({"lr": lr, "dev_acc": m["dev_acc"], "n_train": m["n_train"], "epochs": m["epochs"]})

    # LR tốt nhất theo dev nội bộ; hoà thì chọn LR nhỏ hơn (ổn định hơn)
    best = max(rows, key=lambda r: (r["dev_acc"], -r["lr"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}_{task}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(best_file, {"best_lr": best["lr"], "dev_acc": best["dev_acc"], "grid": rows})
    print(f"[sweep] LR tốt nhất cho {name}/{task}: {best['lr']} (dev {best['dev_acc']:.2f})")
    return float(best["lr"])


def _seed_durations(run_root: Path) -> list[float]:
    """Thời gian các run seed đã xong (không tính run dò LR, vốn ngắn hơn vì dùng tập con)."""
    out = []
    for path in run_root.glob("seed*/metrics.json"):
        m = read_json(path)
        t = m.get("wall_time_s") or (m.get("train_runtime_s") or 0) * 1.2
        if t:
            out.append(float(t))
    return out


def _seed_durations_any_model(runs_root: Path, task: str) -> list[float]:
    out = []
    for model_dir in runs_root.iterdir() if runs_root.exists() else []:
        out += _seed_durations(model_dir / task)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Dò LR (nếu cần) và chạy đủ seed cho một config.")
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="*", help="mặc định lấy `seeds` trong config")
    p.add_argument("--force", action="store_true", help="chạy lại cả những run đã xong")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    name, task = cfg["model"]["name"], cfg["task"]
    run_root = runs_dir(cfg["common"]) / name / task
    try:
        lr = cfg["train"].get("lr")
        if lr is None:
            lr = lr_search(cfg, args.config, args.force, Budget(_known_durations(run_root / "lrsearch")))

        seeds = args.seeds if args.seeds else cfg["seeds"]
        save_seeds = set(cfg.get("save_model_seeds", []))
        own = _seed_durations(run_root)
        if not own:
            # chưa có run nào của config này: mượn thời gian của mô hình khác trên cùng task, nhân 2 cho an toàn
            own = [2.0 * d for d in _seed_durations_any_model(run_root.parent.parent, task)]
        budget = Budget(own)
        for seed in seeds:
            extra = []
            if seed in save_seeds:
                extra.append("--save-model")
            if args.force:
                extra.append("--force")
            done = (run_root / f"seed{seed}" / "metrics.json").exists() and not args.force
            _run(_train_cmd(args.config, seed, float(lr), extra), budget, f"{name}/{task} seed {seed}", done)
    except DeadlineReached as e:
        print(e)
        sys.exit(DEADLINE_EXIT_CODE)

    done = sorted(Path(runs_dir(cfg["common"]) / name / task).glob("seed*/metrics.json"))
    print(f"[sweep] Xong {name}/{task}: {len(done)} run có metrics.json")


if __name__ == "__main__":
    main()
