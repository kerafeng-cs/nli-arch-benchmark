"""Bảng số cho báo cáo phân tích lỗi của một mô hình, theo khuôn báo cáo BERT-base của nhóm.

Chạy:  uv run nli-error-report                  (mặc định --model fnet --ref bert)
       uv run nli-error-report --model moebert  (mô hình khác, vẫn so với BERT)

Đầu vào: runs/<model>/<task>/seed<seed>/predictions/*.jsonl và văn bản GLUE validation.
Đầu ra:  results/error_report/<model>/
    summary.csv             accuracy, macro-F1 của 4 tập, cạnh mô hình tham chiếu
    per_class.csv           precision / recall / F1 từng lớp
    confusion_<set>.csv     ma trận nhầm lẫn (hàng = nhãn GLUE, cột = dự đoán)
    directions.csv          từng hướng nhầm: số lỗi / tổng hàng, cho cả hai mô hình
    agreement.csv           cả hai đúng / chỉ một đúng / cả hai sai trên cùng idx
    samples_<set>.csv       30 lỗi của mô hình, lấy theo hạn ngạch từng hướng nhầm, cột group/note để gán nhóm
    ref_samples_<set>.csv   30 lỗi của mô hình tham chiếu lấy theo cùng cách, kèm dự đoán của mô hình
    heuristics.csv          tỷ lệ đoán C khi có phủ định, đoán E khi trùng từ cao (2 tập MNLI)
    train_cost.csv          thời gian, VRAM, tốc độ train từ metrics.json
    report.md               toàn bộ bảng ở dạng markdown

Cách lấy mẫu giống báo cáo BERT: RTE, QNLI lấy 15 lỗi mỗi hướng nhầm; mỗi tập MNLI
lấy 5 lỗi cho mỗi hướng trong 6 hướng; random_state = 42; sắp lại theo idx.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nli_bench.analyze import has_negation, overlap_ratio, read_predictions, to_markdown
from nli_bench.common import load_yaml, results_dir, runs_dir

# (tên tập, task, file dự đoán, split GLUE, khoá văn bản 1, khoá văn bản 2)
SETS = [
    ("RTE", "rte", "test.jsonl", "validation", "sentence1", "sentence2"),
    ("QNLI", "qnli", "test.jsonl", "validation", "question", "sentence"),
    ("MNLI-m", "mnli", "test_m.jsonl", "validation_matched", "premise", "hypothesis"),
    ("MNLI-mm", "mnli", "test_mm.jsonl", "validation_mismatched", "premise", "hypothesis"),
]
SHORT = {"rte": ["E", "NE"], "qnli": ["E", "NE"], "mnli": ["E", "N", "C"]}
QUOTA = {"rte": 15, "qnli": 15, "mnli": 5}
GROUPS = {
    1: "Ý nghĩa từ và diễn đạt",
    2: "Vai trò và quan hệ",
    3: "Logic và phạm vi",
    4: "Chi tiết không có căn cứ trong tiền đề",
    5: "Suy luận gián tiếp hoặc kiến thức thường thức",
}


def load_records(task: str, split: str, key_a: str, key_b: str, common: dict[str, Any]) -> pd.DataFrame:
    """Văn bản GLUE validation; tách riêng để có thể thay khi kiểm thử không có mạng."""
    from nli_bench.data import load_raw

    raw = load_raw(task, common)[split]
    return pd.DataFrame(
        {
            "idx": [int(i) for i in raw["idx"]],
            "text_a": list(raw[key_a]),
            "text_b": list(raw[key_b]),
            "label": [int(l) for l in raw["label"]],
        }
    )


def attach_preds(df: pd.DataFrame, rows: list[dict[str, Any]], name: str) -> None:
    idx = np.array([r["idx"] for r in rows])
    if len(rows) != len(df) or not (idx == df["idx"].to_numpy()).all():
        raise ValueError(f"{name}: idx trong predictions không khớp dataset ({len(rows)} so với {len(df)} mẫu)")
    labels = np.array([r["label"] for r in rows])
    if not (labels == df["label"].to_numpy()).all():
        raise ValueError(f"{name}: nhãn trong predictions khác nhãn GLUE")
    df[f"pred_{name}"] = [int(r["pred"]) for r in rows]


def confusion_matrix(gold: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    mat = np.zeros((k, k), dtype=int)
    np.add.at(mat, (gold, pred), 1)
    return mat


def per_class(mat: np.ndarray) -> list[dict[str, float]]:
    out = []
    for c in range(len(mat)):
        tp = mat[c, c]
        prec = tp / mat[:, c].sum() if mat[:, c].sum() else 0.0
        rec = tp / mat[c, :].sum() if mat[c, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append({"precision": prec, "recall": rec, "f1": f1})
    return out


def sample_errors(df: pd.DataFrame, model: str, task: str, k: int, random_state: int) -> pd.DataFrame:
    """Hạn ngạch k lỗi cho mỗi hướng nhầm (nhãn thật g -> dự đoán p), sắp lại theo idx."""
    n_cls = len(SHORT[task])
    err = df[df[f"pred_{model}"] != df["label"]]
    parts = []
    for g in range(n_cls):
        for p in range(n_cls):
            if g == p:
                continue
            sub = err[(err["label"] == g) & (err[f"pred_{model}"] == p)]
            parts.append(sub.sample(n=min(k, len(sub)), random_state=random_state))
    return pd.concat(parts).sort_values("idx")


def direction_label(task: str, g: int, p: int) -> str:
    names = SHORT[task]
    return f"{names[g]} → {names[p]}"


def sample_table(sample: pd.DataFrame, model: str, other: str, task: str) -> pd.DataFrame:
    names = SHORT[task]
    out = pd.DataFrame(
        {
            "idx": sample["idx"],
            "direction": [direction_label(task, g, p) for g, p in zip(sample["label"], sample[f"pred_{model}"])],
            "gold": [names[g] for g in sample["label"]],
            f"pred_{model}": [names[p] for p in sample[f"pred_{model}"]],
            f"pred_{other}": [names[p] for p in sample[f"pred_{other}"]],
            f"{other}_ok": sample[f"pred_{other}"] == sample["label"],
            "text_a": sample["text_a"],
            "text_b": sample["text_b"],
        }
    )
    if task == "mnli":
        out["negation_hyp"] = [has_negation(h) for h in sample["text_b"]]
        out["overlap"] = [round(overlap_ratio(a, b), 2) for a, b in zip(sample["text_a"], sample["text_b"])]
    return out


def heuristics(df: pd.DataFrame, models: list[str], set_name: str) -> list[dict[str, Any]]:
    neg = np.array([has_negation(h) for h in df["text_b"]])
    ov = np.array([overlap_ratio(a, b) for a, b in zip(df["text_a"], df["text_b"])])
    gold = df["label"].to_numpy()
    rows = []
    for m in models:
        pred = df[f"pred_{m}"].to_numpy()
        for cond, name, base, target in [
            (neg, "có phủ định", gold != 2, 2),
            (~neg, "không phủ định", gold != 2, 2),
            (ov >= 0.8, "trùng từ ≥ 0,8", gold != 0, 0),
            (ov < 0.8, "trùng từ < 0,8", gold != 0, 0),
        ]:
            mask = cond & base
            hit = int((pred[mask] == target).sum())
            rows.append(
                {
                    "set": set_name,
                    "model": m,
                    "check": "nhãn thật khác C nhưng đoán C" if target == 2 else "nhãn thật khác E nhưng đoán E",
                    "condition": name,
                    "hits": hit,
                    "n": int(mask.sum()),
                    "pct": round(hit / mask.sum() * 100, 2) if mask.sum() else float("nan"),
                }
            )
    return rows


def train_cost(root: Path, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        for task in ("rte", "qnli", "mnli"):
            metrics = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / m / task).glob("seed*/metrics.json"))]
            metrics = [x for x in metrics if "train_runtime_s" in x]
            if not metrics:
                continue
            t = np.array([x["train_runtime_s"] for x in metrics])
            rows.append(
                {
                    "model": m,
                    "task": task,
                    "n_seeds": len(metrics),
                    "n_params": metrics[0]["n_params"],
                    "train_runtime_s_mean": round(float(t.mean()), 2),
                    "train_runtime_s_std": round(float(t.std(ddof=1)), 2) if len(t) > 1 else None,
                    "peak_vram_gib_mean": round(float(np.mean([x["peak_mem_train_gb"] for x in metrics])), 2),
                    "train_samples_per_s_mean": round(float(np.mean([x["train_samples_per_second"] for x in metrics])), 2),
                    "max_len": metrics[0].get("max_len"),
                    "batch_size": metrics[0].get("batch_size"),
                    "epochs": metrics[0].get("epochs"),
                    "n_train": metrics[0].get("n_train"),
                }
            )
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Bảng số cho báo cáo phân tích lỗi (khuôn báo cáo BERT).")
    ap.add_argument("--model", default="fnet")
    ap.add_argument("--ref", default="bert", help="mô hình để đối chiếu trên cùng idx")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args(argv)

    common = load_yaml("configs/common.yaml")
    root = runs_dir(common)
    out = results_dir(common) / "error_report" / args.model
    out.mkdir(parents=True, exist_ok=True)
    models = [args.model, args.ref]

    summary, per_cls, directions, agree, heur = [], [], [], [], []
    md = [f"# Phân tích lỗi {args.model} (seed {args.seed}), đối chiếu {args.ref}\n"]
    for set_name, task, pred_file, split, key_a, key_b in SETS:
        paths = {m: root / m / task / f"seed{args.seed}" / "predictions" / pred_file for m in models}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            print(f"[error-report] Bỏ qua {set_name}: thiếu {missing}")
            continue
        df = load_records(task, split, key_a, key_b, common)
        for m in models:
            attach_preds(df, read_predictions(paths[m]), m)
        gold = df["label"].to_numpy()
        names = SHORT[task]
        k = len(names)

        for m in models:
            pred = df[f"pred_{m}"].to_numpy()
            mat = confusion_matrix(gold, pred, k)
            pc = per_class(mat)
            correct = int(np.trace(mat))
            summary.append(
                {
                    "set": set_name,
                    "model": m,
                    "n": len(df),
                    "correct": correct,
                    "wrong": len(df) - correct,
                    "accuracy": round(correct / len(df) * 100, 2),
                    "macro_f1": round(float(np.mean([c["f1"] for c in pc])) * 100, 2),
                }
            )
            for c, row in zip(names, pc):
                per_cls.append({"set": set_name, "model": m, "class": c, **{kk: round(v * 100, 2) for kk, v in row.items()}})
            for g in range(k):
                for p in range(k):
                    if g != p:
                        directions.append(
                            {
                                "set": set_name,
                                "model": m,
                                "direction": direction_label(task, g, p),
                                "errors": int(mat[g, p]),
                                "row_total": int(mat[g].sum()),
                                "pct": round(mat[g, p] / mat[g].sum() * 100, 2),
                            }
                        )
            if m == args.model:
                cm = pd.DataFrame(mat, index=names, columns=names)
                cm["Tổng hàng"] = cm.sum(axis=1)
                cm.to_csv(out / f"confusion_{set_name}.csv", index_label="gold \\ pred")
                md.append(f"## {set_name}: ma trận nhầm lẫn {args.model}\n\n" + to_markdown(cm.reset_index(names="gold \\ pred")))

        ok = {m: df[f"pred_{m}"] == df["label"] for m in models}
        a, r = args.model, args.ref
        agree.append(
            {
                "set": set_name,
                "both_right": int((ok[a] & ok[r]).sum()),
                f"only_{r}_right": int((~ok[a] & ok[r]).sum()),
                f"only_{a}_right": int((ok[a] & ~ok[r]).sum()),
                "both_wrong": int((~ok[a] & ~ok[r]).sum()),
                "same_pred_pct": round(float((df[f"pred_{a}"] == df[f"pred_{r}"]).mean() * 100), 2),
            }
        )

        quota = QUOTA[task]
        own = sample_errors(df, a, task, quota, args.random_state)
        sample_table(own, a, r, task).assign(group="", note="").to_csv(out / f"samples_{set_name}.csv", index=False, encoding="utf-8-sig")
        ref = sample_errors(df, r, task, quota, args.random_state)
        sample_table(ref, r, a, task).to_csv(out / f"ref_samples_{set_name}.csv", index=False, encoding="utf-8-sig")
        print(
            f"[error-report] {set_name}: {len(own)} lỗi {a} đã lấy ({int(own[f'pred_{r}'].eq(own['label']).sum())} câu {r} đúng); "
            f"{len(ref)} lỗi {r} theo cùng cách ({int(ref[f'pred_{a}'].eq(ref['label']).sum())} câu {a} đúng)"
        )
        if task == "mnli":
            heur += heuristics(df, models, set_name)

    if not summary:
        raise SystemExit("Không có tập nào đủ dự đoán cho cả hai mô hình")

    tables = {
        "summary": pd.DataFrame(summary),
        "per_class": pd.DataFrame(per_cls),
        "directions": pd.DataFrame(directions),
        "agreement": pd.DataFrame(agree),
        "heuristics": pd.DataFrame(heur),
        "train_cost": train_cost(root, models),
    }
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    for name in ("summary", "directions", "agreement", "heuristics", "per_class", "train_cost"):
        if not tables[name].empty:
            md.append(f"## {name}\n\n" + to_markdown(tables[name]))
    md.append("## Nhóm lỗi\n\n" + "\n".join(f"{k}. {v}" for k, v in GROUPS.items()) + "\n\nĐiền cột `group` (1–5) trong samples_*.csv.")
    (out / "report.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    print(tables["summary"].to_string(index=False))
    print(f"[error-report] Đã ghi kết quả vào {out}")


if __name__ == "__main__":
    main()
