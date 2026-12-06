#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm theo đúng thứ tự phụ thuộc trong kế hoạch.
# Chạy lại an toàn: run nào đã có metrics.json sẽ được bỏ qua.
#
#   bash scripts/run_all.sh            # tất cả
#   bash scripts/run_all.sh rte        # chỉ một task (rte | qnli | mnli)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -gt 0 ]; then
    TASKS=("$@")
else
    TASKS=(rte qnli mnli)
fi

# Phase 1: BERT-base trước, vì checkpoint seed 11 là teacher của MoEBERT
for t in "${TASKS[@]}"; do
    uv run nli-sweep --config "configs/bert_${t}.yaml"
done

# Phase 2-4
for m in deberta fnet moebert; do
    for t in "${TASKS[@]}"; do
        uv run nli-sweep --config "configs/${m}_${t}.yaml"
    done
done

# Phase 5-6
uv run nli-cost
uv run nli-analyze
