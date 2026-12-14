"""Tổng hợp mọi kết quả trong runs/ thành bảng, hình và phân tích lỗi.

    uv run nli-analyze

Đầu ra trong results/:
    main_table.csv / main_table.md        accuracy mean ± std theo (model, task)
    reproduce_table.md                    so với số công bố trong paper, kèm độ lệch
    cost_table.csv / cost_table.md        gộp results/cost/*.json + thời gian train MNLI
    tradeoff.png                          accuracy MNLI-m theo chi phí, có đường biên Pareto
    error/                                phân tích lỗi trên MNLI dev-m (seed 11)
        slice_accuracy.csv                accuracy theo lát cắt × mô hình
        heuristic_errors.csv              tỉ lệ đoán C sai khi có phủ định, đoán E sai khi trùng từ nhiều
        confusion_<model>.csv             ma trận nhầm lẫn
        agreement_patterns.csv            số mẫu theo tổ hợp đúng/sai của các mô hình
        pairwise_agreement.csv            tỉ lệ hai mô hình dự đoán giống nhau
        examples_*.jsonl                  ví dụ cụ thể để đọc tay
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from nli_bench.common import MODEL_ORDER, load_yaml, read_json, resolve, results_dir, runs_dir

# (task, khoá metric trong metrics.json, tên cột hiển thị)
METRICS = [
    ("rte", "test_acc", "RTE"),
    ("qnli", "test_acc", "QNLI"),
    ("mnli", "test_m_acc", "MNLI-m"),
    ("mnli", "test_mm_acc", "MNLI-mm"),
]

# Số công bố (accuracy trên dev GLUE). Nguồn ghi trong cột source.
PUBLISHED: dict[str, list[dict[str, Any]]] = {
    "bert": [
        {"source": "MoEBERT Table 1 (TB 3 lần)", "RTE": 63.5, "QNLI": 91.1, "MNLI-m": 84.5, "MNLI-mm": 84.4},
        {"source": "FNet Table 2 (tốt nhất nhiều lần)", "RTE": 69.0, "QNLI": 91.0, "MNLI-m": 84.0, "MNLI-mm": 81.0},
    ],
    "deberta": [
        {"source": "DeBERTa Table 3 (TB 5 seed)", "MNLI-m": 88.8, "MNLI-mm": 88.5},
    ],
    "fnet": [
        {"source": "FNet Table 2 (tốt nhất nhiều lần)", "RTE": 63.0, "QNLI": 80.0, "MNLI-m": 72.0, "MNLI-mm": 73.0},
    ],
    "moebert": [
        {"source": "MoEBERT Table 1 (TB 3 lần)", "RTE": 74.0, "QNLI": 91.3, "MNLI-m": 84.5, "MNLI-mm": 84.8},
    ],
}

MNLI_LABELS = ("entailment", "neutral", "contradiction")
SEED_DIR = re.compile(r"^seed\d+$")  # bỏ qua run có tag như seed11_smoke


# ---------------------------------------------------------------------------
# Bảng accuracy
# ---------------------------------------------------------------------------


def collect_runs(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.glob("*/*/seed*/metrics.json")):
        if not SEED_DIR.match(path.parent.name):
            continue
        rows.append(read_json(path))
    return pd.DataFrame(rows)


def _order(models: list[str]) -> list[str]:
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in MODEL_ORDER)


def accuracy_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in _order(runs["model"].unique().tolist()):
        for task, key, label in METRICS:
            sub = runs[(runs["model"] == model) & (runs["task"] == task)]
            if key not in sub or sub[key].dropna().empty:
                continue
            vals = sub[key].dropna().to_numpy(dtype=float)
            rows.append(
                {
                    "model": model,
                    "metric": label,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n_seeds": len(vals),
                    "seeds": " ".join(str(s) for s in sorted(sub["seed"].tolist())),
                }
            )
    return pd.DataFrame(rows)


def fmt_mean_std(mean: float, std: float, n: int) -> str:
    return f"{mean:.2f} ± {std:.2f} (n={n})" if n > 1 else f"{mean:.2f} (n=1)"


def to_markdown(df: pd.DataFrame) -> str:
    """Bảng markdown đơn giản, không cần thư viện tabulate."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


def pivot_accuracy(acc: pd.DataFrame) -> pd.DataFrame:
    labels = [m[2] for m in METRICS]
    rows = []
    for model in _order(acc["model"].unique().tolist()):
        row = {"model": model}
        for label in labels:
            hit = acc[(acc["model"] == model) & (acc["metric"] == label)]
            row[label] = fmt_mean_std(hit["mean"].iloc[0], hit["std"].iloc[0], int(hit["n_seeds"].iloc[0])) if len(hit) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def reproduce_table(acc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in _order(acc["model"].unique().tolist()):
        for _, r in acc[acc["model"] == model].iterrows():
            for pub in PUBLISHED.get(model, []):
                ours = fmt_mean_std(r["mean"], r["std"], int(r["n_seeds"]))
                if r["metric"] in pub:
                    p = pub[r["metric"]]
                    rows.append({"model": model, "metric": r["metric"], "nhóm": ours, "công bố": p, "lệch": round(r["mean"] - p, 2), "nguồn": pub["source"]})
                else:
                    rows.append({"model": model, "metric": r["metric"], "nhóm": ours, "công bố": "không báo", "lệch": "", "nguồn": pub["source"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bảng chi phí + trade-off
# ---------------------------------------------------------------------------


def _train_time_s(root: Path, model: str, task: str = "mnli") -> float | None:
    path = root / model / task / "seed11" / "metrics.json"
    if not path.exists():
        return None
    return read_json(path).get("train_runtime_s")


def cost_table(cost_dir: Path, root: Path) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        path = cost_dir / f"{model}.json"
        if not path.exists():
            continue
        c = read_json(path)
        train_s = _train_time_s(root, model)
        total_s = train_s
        if model == "moebert" and train_s is not None:
            m = read_json(root / model / "mnli" / "seed11" / "metrics.json")
            teacher_s = _train_time_s(root, "bert") or 0.0
            total_s = train_s + float(m.get("importance_time_s", 0.0)) + teacher_s
        rows.append(
            {
                "model": model,
                "weights": c.get("weights"),
                "params_M": round(c["n_params"] / 1e6, 1),
                "params_per_token_M": round(c["n_params_per_token"] / 1e6, 1),
                "GFLOPs@128": round(c.get("gflops_128", float("nan")), 2),
                "GFLOPs@512": round(c.get("gflops_512", float("nan")), 2),
                "train_mnli_min": round(train_s / 60, 1) if train_s else None,
                "train_mnli_total_min": round(total_s / 60, 1) if total_s else None,
                "gpu_native_samples_s": round(c["gpu_native_samples_per_s"], 1) if "gpu_native_samples_per_s" in c else None,
                "gpu_native_seq_len": c.get("gpu_native_seq_len"),
                "gpu_fixed128_samples_s": round(c["gpu_fixed128_samples_per_s"], 1) if "gpu_fixed128_samples_per_s" in c else None,
                "cpu_ms": round(c["cpu_ms_mean"], 1) if "cpu_ms_mean" in c else None,
                "peak_mem_infer_gb": round(c["gpu_native_peak_mem_infer_gb"], 2) if "gpu_native_peak_mem_infer_gb" in c else None,
                "gpu": c.get("env", {}).get("gpu", "cpu"),
            }
        )
    return pd.DataFrame(rows)


def pareto_front(points: list[tuple[str, float, float]]) -> list[str]:
    """points = (tên, chi phí x — càng nhỏ càng tốt, accuracy y — càng lớn càng tốt)."""
    front = []
    for name, x, y in points:
        dominated = any(
            (x2 <= x and y2 >= y) and (x2 < x or y2 > y)
            for n2, x2, y2 in points
            if n2 != name
        )
        if not dominated:
            front.append(name)
    return front


def tradeoff_plot(acc: pd.DataFrame, cost: pd.DataFrame, out_path: Path) -> list[str] | None:
    # Kernel Jupyter (Kaggle/Colab) đặt MPLBACKEND=module://matplotlib_inline..., venv của uv không có gói đó
    # -> matplotlib lỗi ngay khi import. Bỏ biến này để dùng backend Agg.
    if os.environ.get("MPLBACKEND", "").startswith("module://"):
        os.environ.pop("MPLBACKEND")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mnli = acc[acc["metric"] == "MNLI-m"].set_index("model")
    if cost.empty or mnli.empty:
        return None
    use_time = cost["gpu_native_samples_s"].notna().all()
    pts, errs = [], []
    for _, c in cost.iterrows():
        if c["model"] not in mnli.index:
            continue
        # chi phí: thời gian suy luận mỗi 1000 mẫu (ms) nếu có GPU, không thì GFLOPs@128
        x = 1e6 / c["gpu_native_samples_s"] if use_time else c["GFLOPs@128"]
        pts.append((c["model"], float(x), float(mnli.loc[c["model"], "mean"])))
        errs.append(float(mnli.loc[c["model"], "std"]))
    if not pts:
        return None
    front = pareto_front(pts)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rank = {name: i for i, (name, _, _) in enumerate(sorted(pts, key=lambda p: p[1]))}
    for (name, x, y), e in zip(pts, errs):
        on_front = name in front
        ax.errorbar(x, y, yerr=e, fmt="o", ms=8, color="#1f4e79" if on_front else "#9aa5b1", capsize=3)
        # so le nhãn trên / dưới theo thứ tự trục x để hai điểm gần nhau không đè chữ
        dy = 8 if rank[name] % 2 == 0 else -16
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, dy), fontsize=10)
    fp = sorted((p for p in pts if p[0] in front), key=lambda p: p[1])
    if len(fp) > 1:
        ax.plot([p[1] for p in fp], [p[2] for p in fp], "--", color="#1f4e79", lw=1, label="biên Pareto")
        ax.legend(loc="best", frameon=False)
    ax.set_xlabel("ms suy luận cho 1000 mẫu MNLI dev-m (GPU, fp16)" if use_time else "GFLOPs mỗi mẫu @128 token")
    ax.set_ylabel("Accuracy MNLI-m (%)")
    ax.set_title("Độ chính xác và chi phí suy luận")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return front


# ---------------------------------------------------------------------------
# Phân tích lỗi (MNLI dev-m)
# ---------------------------------------------------------------------------

NEG_WORDS = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "nowhere", "cannot"}
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
OVERLAP_BINS = [(0.0, 0.5, "[0, 0.5)"), (0.5, 0.8, "[0.5, 0.8)"), (0.8, 1.0000001, "[0.8, 1]")]


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def has_negation(text: str) -> bool:
    return any(w in NEG_WORDS or w.endswith("n't") for w in words(text))


def overlap_ratio(premise: str, hypothesis: str) -> float:
    hw = set(words(hypothesis))
    if not hw:
        return 0.0
    return len(hw & set(words(premise))) / len(hw)


def overlap_bin(r: float) -> str:
    for lo, hi, label in OVERLAP_BINS:
        if lo <= r < hi:
            return label
    return OVERLAP_BINS[-1][2]


def quartile_labels(values: np.ndarray) -> list[str]:
    """Chia 4 nhóm theo tứ phân vị, nhãn dạng nửa mở [lo, hi); nhóm cuối đóng [lo, max]."""
    edges = np.quantile(values, [0.25, 0.5, 0.75])
    lo_all, hi_all = int(values.min()), int(values.max())
    bounds = [lo_all, *[int(e) for e in edges], hi_all]
    labels = []
    for v in values:
        q = int(np.searchsorted(edges, v, side="right"))
        lo, hi = bounds[q], bounds[q + 1]
        labels.append(f"Q{q + 1} [{lo}, {hi}]" if q == 3 else f"Q{q + 1} [{lo}, {hi})")
    return labels


def read_predictions(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_frame(
    records: list[dict[str, Any]],
    preds: dict[str, list[dict[str, Any]]],
    length_fn: Callable[[str, str], int],
    genre_map: dict[tuple[str, str], str] | None,
) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for model, rows in preds.items():
        if len(rows) != len(df):
            raise ValueError(f"{model}: {len(rows)} dự đoán nhưng dev-m có {len(df)} mẫu")
        idx = np.array([r["idx"] for r in rows])
        if not (idx == df["idx"].to_numpy()).all():
            raise ValueError(f"{model}: thứ tự idx trong predictions không khớp dataset")
        df[f"pred_{model}"] = [r["pred"] for r in rows]
        df[f"ok_{model}"] = df[f"pred_{model}"] == df["label"]

    df["negation"] = ["có phủ định" if has_negation(h) else "không phủ định" for h in df["hypothesis"]]
    df["overlap"] = [overlap_bin(overlap_ratio(p, h)) for p, h in zip(df["premise"], df["hypothesis"])]
    lengths = np.array([length_fn(p, h) for p, h in zip(df["premise"], df["hypothesis"])])
    df["length"] = quartile_labels(lengths)
    df["n_tokens"] = lengths
    if genre_map:
        df["genre"] = [genre_map.get((p, h), "unknown") for p, h in zip(df["premise"], df["hypothesis"])]
    df["gold"] = [MNLI_LABELS[i] for i in df["label"]]
    return df


def slice_accuracy(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    slice_cols = [c for c in ("negation", "overlap", "length", "genre", "gold") if c in df]
    rows = [{"slice": "all", "value": "all", "n": len(df), **{f"acc_{m}": round(df[f"ok_{m}"].mean() * 100, 2) for m in models}}]
    for col in slice_cols:
        for value, sub in sorted(df.groupby(col), key=lambda kv: str(kv[0])):
            row = {"slice": col, "value": value, "n": len(sub)}
            for m in models:
                row[f"acc_{m}"] = round(sub[f"ok_{m}"].mean() * 100, 2)
            dist = sub["label"].value_counts(normalize=True)
            row["gold_E/N/C_%"] = "/".join(f"{dist.get(i, 0) * 100:.0f}" for i in range(3))
            row["small_slice"] = len(sub) < 100
            rows.append(row)
    return pd.DataFrame(rows)


def heuristic_errors(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Kiểm 2 giả thuyết trong kế hoạch: phủ định -> đoán contradiction; trùng từ nhiều -> đoán entailment."""
    rows = []
    neg = df[(df["negation"] == "có phủ định") & (df["label"] != 2)]
    no_neg = df[(df["negation"] == "không phủ định") & (df["label"] != 2)]
    hi = df[(df["overlap"] == "[0.8, 1]") & (df["label"] != 0)]
    lo = df[(df["overlap"] != "[0.8, 1]") & (df["label"] != 0)]
    for m in models:
        rows.append(
            {
                "model": m,
                "P(đoán C | có phủ định, gold≠C) %": round((neg[f"pred_{m}"] == 2).mean() * 100, 2),
                "P(đoán C | không phủ định, gold≠C) %": round((no_neg[f"pred_{m}"] == 2).mean() * 100, 2),
                "n_neg": len(neg),
                "P(đoán E | overlap≥0.8, gold≠E) %": round((hi[f"pred_{m}"] == 0).mean() * 100, 2),
                "P(đoán E | overlap<0.8, gold≠E) %": round((lo[f"pred_{m}"] == 0).mean() * 100, 2),
                "n_high_overlap": len(hi),
            }
        )
    return pd.DataFrame(rows)


def confusion(df: pd.DataFrame, model: str) -> pd.DataFrame:
    mat = np.zeros((3, 3), dtype=int)
    for g, p in zip(df["label"], df[f"pred_{model}"]):
        mat[g, p] += 1
    return pd.DataFrame(mat, index=[f"gold_{l}" for l in MNLI_LABELS], columns=[f"pred_{l}" for l in MNLI_LABELS])


def agreement(df: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pattern = df[[f"ok_{m}" for m in models]].apply(
        lambda r: " ".join(f"{m}:{'đúng' if r[f'ok_{m}'] else 'sai'}" for m in models), axis=1
    )
    patterns = pattern.value_counts().rename_axis("pattern").reset_index(name="n")
    patterns["pct"] = (patterns["n"] / len(df) * 100).round(2)
    pair = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            pair.loc[a, b] = round((df[f"pred_{a}"] == df[f"pred_{b}"]).mean() * 100, 2)
    return patterns, pair


def dump_examples(df: pd.DataFrame, models: list[str], out_dir: Path, k: int = 30) -> dict[str, int]:
    oks = df[[f"ok_{m}" for m in models]]
    groups = {"all_wrong": ~oks.any(axis=1)}
    if len(models) > 1:
        for m in models:
            others = [f"ok_{o}" for o in models if o != m]
            groups[f"only_{m}_wrong"] = (~df[f"ok_{m}"]) & df[others].all(axis=1)
            groups[f"only_{m}_right"] = df[f"ok_{m}"] & (~df[others]).all(axis=1)
    counts = {}
    for name, mask in groups.items():
        sub = df[mask]
        counts[name] = int(len(sub))
        with open(out_dir / f"examples_{name}.jsonl", "w", encoding="utf-8") as f:
            for _, r in sub.head(k).iterrows():
                row = {
                    "idx": int(r["idx"]),
                    "premise": r["premise"],
                    "hypothesis": r["hypothesis"],
                    "gold": r["gold"],
                    **{f"pred_{m}": MNLI_LABELS[int(r[f"pred_{m}"])] for m in models},
                    "negation": r["negation"],
                    "overlap": r["overlap"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return counts


def error_analysis(
    records: list[dict[str, Any]],
    preds: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    length_fn: Callable[[str, str], int],
    genre_map: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = _order(list(preds))
    df = build_frame(records, preds, length_fn, genre_map)

    slice_accuracy(df, models).to_csv(out_dir / "slice_accuracy.csv", index=False)
    heuristic_errors(df, models).to_csv(out_dir / "heuristic_errors.csv", index=False)
    for m in models:
        confusion(df, m).to_csv(out_dir / f"confusion_{m}.csv")
    patterns, pair = agreement(df, models)
    patterns.to_csv(out_dir / "agreement_patterns.csv", index=False)
    pair.to_csv(out_dir / "pairwise_agreement.csv", index_label="model")
    counts = dump_examples(df, models, out_dir)
    df.drop(columns=["premise", "hypothesis"]).to_csv(out_dir / "per_example.csv", index=False)
    return {"models": models, "n": len(df), "example_counts": counts}


def _length_fn(common: dict[str, Any]) -> Callable[[str, str], int]:
    bert_dir = resolve(common.get("models_dir", "models")) / "bert-base-uncased"
    if (bert_dir / "config.json").exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(bert_dir))
        return lambda p, h: len(tok(p, h)["input_ids"])
    print("[analyze] Không có tokenizer BERT, đo độ dài bằng số từ")
    return lambda p, h: len(words(p)) + len(words(h))


def _genre_map(common: dict[str, Any]) -> dict[tuple[str, str], str] | None:
    path = resolve(common.get("data_dir", "data")) / "multi_nli_validation_matched"
    if not (path / "dataset_info.json").exists():
        return None
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    return {(p, h): g for p, h, g in zip(list(ds["premise"]), list(ds["hypothesis"]), list(ds["genre"]))}


# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Tổng hợp kết quả, vẽ trade-off, phân tích lỗi.")
    p.add_argument("--skip-error", action="store_true")
    p.add_argument("--error-seed", type=int, default=11)
    args = p.parse_args(argv)

    common = load_yaml("configs/common.yaml")
    root = runs_dir(common)
    out = results_dir(common)
    out.mkdir(parents=True, exist_ok=True)

    runs = collect_runs(root)
    if runs.empty:
        raise SystemExit(f"Chưa có run nào trong {root}")
    acc = accuracy_table(runs)
    acc.to_csv(out / "main_table.csv", index=False)
    (out / "main_table.md").write_text(to_markdown(pivot_accuracy(acc)), encoding="utf-8")
    (out / "reproduce_table.md").write_text(to_markdown(reproduce_table(acc)), encoding="utf-8")
    print(to_markdown(pivot_accuracy(acc)))

    cost = cost_table(out / "cost", root)
    if not cost.empty:
        cost.to_csv(out / "cost_table.csv", index=False)
        (out / "cost_table.md").write_text(to_markdown(cost), encoding="utf-8")
        front = tradeoff_plot(acc, cost, out / "tradeoff.png")
        print(f"[analyze] Biên Pareto: {front}")
    else:
        print("[analyze] Chưa có results/cost/*.json — chạy `uv run nli-cost` để có bảng chi phí")

    if not args.skip_error:
        preds = {}
        for model in MODEL_ORDER:
            path = root / model / "mnli" / f"seed{args.error_seed}" / "predictions" / "test_m.jsonl"
            if path.exists():
                preds[model] = read_predictions(path)
        if preds:
            from nli_bench.data import load_raw

            raw = load_raw("mnli", common)["validation_matched"]
            records = [
                {"idx": int(i), "premise": p_, "hypothesis": h, "label": int(l)}
                for i, p_, h, l in zip(list(raw["idx"]), list(raw["premise"]), list(raw["hypothesis"]), list(raw["label"]))
            ]
            info = error_analysis(records, preds, out / "error", _length_fn(common), _genre_map(common))
            print(f"[analyze] Phân tích lỗi cho {info['models']} trên {info['n']} mẫu: {info['example_counts']}")
        else:
            print("[analyze] Chưa có predictions MNLI seed 11 nào — bỏ qua phân tích lỗi")
    print(f"[analyze] Đã ghi kết quả vào {out}")


if __name__ == "__main__":
    main()
