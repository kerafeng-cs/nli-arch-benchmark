"""Phase 0: kiểm tra tỉ lệ cặp câu bị cắt ở 128 / 256 / 512 token, cho từng task và tokenizer.

    uv run nli-stats

Ghi results/length_stats.csv. Nếu RTE hoặc QNLI có hơn 2% cặp bị cắt ở 256 token,
cân nhắc nâng train.max_len lên 512 trong config (và ghi lại lý do).
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from nli_bench.common import load_yaml, resolve, results_dir
from nli_bench.data import TASKS, load_raw
from nli_bench.modeling import load_tokenizer

TOKENIZERS = {
    "bert": "models/bert-base-uncased",
    "deberta": "models/deberta-base",
    "fnet": "models/fnet-base",
}
LIMITS = (128, 256, 512)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Thống kê độ dài cặp câu sau tokenize.")
    p.add_argument("--sample", type=int, default=20000, help="số mẫu tối đa mỗi split (để chạy nhanh)")
    args = p.parse_args(argv)

    common = load_yaml("configs/common.yaml")
    rows = []
    for tok_name, tok_dir in TOKENIZERS.items():
        if not (resolve(tok_dir) / "config.json").exists():
            print(f"[stats] Bỏ qua {tok_name}: chưa có {tok_dir}")
            continue
        tokenizer = load_tokenizer(resolve(tok_dir))
        for task, spec in TASKS.items():
            raw = load_raw(task, common)
            k1, k2 = spec.text_keys
            for split in ["train", *spec.tests.values()]:
                ds = raw[split]
                if len(ds) > args.sample:
                    ds = ds.shuffle(seed=0).select(range(args.sample))
                enc = tokenizer(list(ds[k1]), list(ds[k2]), truncation=False)
                lengths = np.array([len(x) for x in enc["input_ids"]])
                row = {
                    "tokenizer": tok_name,
                    "task": task,
                    "split": split,
                    "n": len(lengths),
                    "mean_len": round(float(lengths.mean()), 1),
                    "p95_len": int(np.percentile(lengths, 95)),
                    "max_len": int(lengths.max()),
                }
                for limit in LIMITS:
                    row[f"pct_over_{limit}"] = round(float((lengths > limit).mean() * 100), 2)
                rows.append(row)
                print(row)

    if not rows:
        raise SystemExit("Chưa có tokenizer nào trong models/. Chạy `uv run nli-download` trước.")
    out = results_dir(common) / "length_stats.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[stats] Đã ghi {out}")


if __name__ == "__main__":
    main()
