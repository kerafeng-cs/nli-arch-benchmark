"""Demo Gradio 3 Tab cho nli-arch-benchmark (chạy local hoặc Hugging Face Spaces).

    uv sync --extra demo
    uv run nli-demo              # mở http://127.0.0.1:7860
    uv run nli-demo --share      # tạo link công khai tạm thời
"""

from __future__ import annotations

from nli_bench.common import force_single_gpu

force_single_gpu()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from nli_bench.analyze import has_negation, overlap_ratio, words  # noqa: E402
from nli_bench.common import MODEL_ORDER, load_yaml, results_dir, runs_dir  # noqa: E402
from nli_bench.modeling import MoEBertForSequenceClassification, load_any_classifier  # noqa: E402

LABELS = ("entailment", "neutral", "contradiction")
MAX_LEN = {"fnet": 512}  # FNet cần pad cố định 512 như lúc train

EXPERT_COLORS = {
    "Expert 0": "#dbeafe",
    "Expert 1": "#dcfce7",
    "Expert 2": "#fef3c7",
    "Expert 3": "#fce7f3",
}

EXAMPLES = [
    ["The cat sat on the mat all afternoon.", "The cat was sitting."],
    ["The cat sat on the mat all afternoon.", "The cat did not sit anywhere."],
    ["The doctor called the lawyer before the meeting.", "The lawyer called the doctor before the meeting."],
    ["Candidates must submit a set of fingerprints for review by the FBI.", "People that want the job have to have their fingerprints sent to the FBI."],
    ["Sir James's presence in Manchester was not accidental.", "Manchester was not the place that Sir James had intended to go."],
    ["She bought a new laptop last week.", "She owns a computer that she likes."],
]

ERROR_GROUP_LABELS = {
    "examples_only_moebert_wrong.jsonl": "Chỉ MoEBERT sai (BERT & FNet đúng)",
    "examples_only_moebert_right.jsonl": "Chỉ MoEBERT đúng (BERT & FNet sai)",
    "examples_only_fnet_wrong.jsonl": "Chỉ FNet sai (BERT & MoEBERT đúng)",
    "examples_only_fnet_right.jsonl": "Chỉ FNet đúng",
    "examples_only_bert_wrong.jsonl": "Chỉ BERT sai",
    "examples_only_bert_right.jsonl": "Chỉ BERT đúng",
    "examples_all_wrong.jsonl": "Tất cả mô hình đều sai",
}

ATTRIBUTION_MD = """### Nguồn mã nguồn gốc & Phần nhóm tự viết / chỉnh sửa

- **Mã nguồn & mô hình pretrained gốc:**
  - `BERT-base`: `bert-base-uncased` (Devlin et al., NAACL 2019 — Hugging Face Transformers).
  - `DeBERTa-base`: `microsoft/deberta-base` (He et al., ICLR 2021).
  - `FNet-base`: `google/fnet-base` (Lee-Thorp et al., NAACL 2022).
  - `MoEBERT`: bài báo *MoEBERT: from BERT to Mixture-of-Experts via Importance-Guided Adaptation* (Zuo et al., NAACL 2022), mã nguồn gốc tại [SimiaoZuo/MoEBERT](https://github.com/SimiaoZuo/MoEBERT) (commit `cd21f57`).
- **Phần nhóm tự viết & chỉnh sửa:**
  - Xây dựng framework benchmark dùng chung `nli_bench` thống nhất cách chia dữ liệu (`splits/`, `split_seed=2026`), pipeline huấn luyện (`train.py`, `sweep.py`), đo chi phí trên cùng phần cứng (`cost.py` dùng `FlopCounterMode`) và phân tích lỗi tự động (`analyze.py`).
  - Cài đặt lại kiến trúc `HashMoEFFN`, `compute_importance` (Taylor bậc 1) và `DistillTrainer` (`CE + λ·(MSE hidden + symmetric KL)`) trên PyTorch 2.x / Transformers 4.x trong `modeling.py` và `train.py`.
  - Nâng cấp giao diện Demo Gradio 3 Tab (`demo.py`): thêm biểu đồ xác suất & độ trễ, cảnh báo bẫy heuristic (`phủ định`, `word overlap`), trực quan hóa **Token → Expert routing** của MoEBERT, tab **Error Explorer** đọc trực tiếp lỗi MNLI, và đóng gói triển khai trên Hugging Face Spaces.
"""


def _load_common() -> dict[str, Any]:
    try:
        return load_yaml("configs/common.yaml")
    except Exception:
        return {"runs_dir": "runs", "results_dir": "results"}


def _has_checkpoint(model_dir: Path) -> bool:
    return (model_dir / "config.json").exists() or (model_dir / "moebert_config.json").exists()


def _param_summary(model: torch.nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters()) / 1e6
    if isinstance(model, MoEBertForSequenceClassification):
        active = model.num_params_per_token() / 1e6
        return f"{active:.1f}M / {total:.1f}M"
    return f"{total:.1f}M"


def load_models() -> dict[str, tuple[torch.nn.Module, Any]]:
    """Nạp checkpoint MNLI seed 11 từ local runs/ hoặc fallback từ HF_MODELS_REPO."""
    if not torch.cuda.is_available():
        torch.set_num_threads(min(2, os.cpu_count() or 2))

    common = _load_common()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_repo = os.environ.get("HF_MODELS_REPO", "").strip()
    models: dict[str, tuple[torch.nn.Module, Any]] = {}

    for name in MODEL_ORDER:
        model_dir = runs_dir(common) / name / "mnli" / "seed11" / "model"
        if not _has_checkpoint(model_dir) and hf_repo:
            try:
                from huggingface_hub import snapshot_download

                snap = Path(
                    snapshot_download(
                        repo_id=hf_repo,
                        allow_patterns=[f"{name}/*"],
                    )
                )
                cand = snap / name / "mnli" / "seed11" / "model"
                model_dir = cand if _has_checkpoint(cand) else (snap / name)
            except Exception as exc:
                print(f"[demo] Không tải được {name} từ {hf_repo}: {exc}")
                continue

        if not _has_checkpoint(model_dir):
            print(f"[demo] Bỏ qua {name}: chưa có checkpoint tại {model_dir}")
            continue

        try:
            model, tokenizer = load_any_classifier(model_dir, num_labels=3)
            models[name] = (model.to(device).eval(), tokenizer)
            print(f"[demo] Đã nạp {name} từ {model_dir}")
        except Exception as exc:
            print(f"[demo] Lỗi nạp {name}: {exc}")

    return models


def _moebert_routing(
    model: torch.nn.Module,
    tokenizer: Any,
    premise: str,
    hypothesis: str,
    layer_idx: int,
) -> tuple[list[tuple[str, str]], str]:
    if not isinstance(model, MoEBertForSequenceClassification):
        return [], "_Chưa nạp mô hình MoEBERT._"
    moe_layers = model.moe_modules
    if not moe_layers:
        return [], "_Không tìm thấy lớp HashMoEFFN._"

    layer_idx = max(0, min(int(layer_idx), len(moe_layers) - 1))
    enc = tokenizer(premise, hypothesis, truncation=True, max_length=128, return_tensors="pt")
    ids = enc["input_ids"][0]
    hash_list = moe_layers[layer_idx].hash_list.detach().cpu()
    routes = hash_list[ids].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids.tolist())

    highlighted = [(tok, f"Expert {k}") for tok, k in zip(tokens, routes)]
    counts = Counter(routes)
    dist = " | ".join(f"**Expert {k}:** {counts.get(k, 0)} token" for k in range(moe_layers[layer_idx].num_experts))
    active_m = model.num_params_per_token() / 1e6
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    summary = (
        f"**Tầng đang xem:** Layer {layer_idx} (tổng {len(tokens)} token) — "
        f"**Tham số hoạt động:** `{active_m:.1f}M / {total_m:.1f}M` (`-38.8%`)\n\n{dist}"
    )
    return highlighted, summary


def _make_charts(probs_map: dict[str, list[float]], lat_map: dict[str, float]):
    names = list(probs_map)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1.0]})

    x = list(range(len(LABELS)))
    width = 0.78 / max(len(names), 1)
    palette = ["#1f4e79", "#2e8b57", "#d97706", "#7c3aed"]
    for idx, name in enumerate(names):
        offset = (idx - (len(names) - 1) / 2) * width
        ax1.bar(
            [v + offset for v in x],
            probs_map[name],
            width=width,
            label=name,
            color=palette[idx % len(palette)],
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(LABELS)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Xác suất")
    ax1.set_title("Phân phối xác suất dự đoán")
    ax1.legend(frameon=False, fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)

    bar_colors = [palette[i % len(palette)] for i in range(len(names))]
    bars = ax2.bar(names, [lat_map[n] for n in names], color=bar_colors, width=0.55)
    ax2.set_ylabel("Độ trễ (ms)")
    ax2.set_title("Thời gian suy luận (1 cặp câu)")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25)
    for bar, name in zip(bars, names):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{lat_map[name]:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def _input_analysis_md(premise: str, hypothesis: str) -> str:
    neg = has_negation(hypothesis)
    ov = overlap_ratio(premise, hypothesis)
    pw, hw = words(premise), words(hypothesis)
    shared = sorted(set(pw) & set(hw))
    flags = []
    if neg:
        flags.append("Có từ phủ định trong Hypothesis (dễ kích hoạt bẫy đoán `contradiction`).")
    if ov >= 0.8:
        flags.append("Word overlap ≥ 80% (dễ kích hoạt bẫy đoán `entailment`).")
    if ov < 0.5:
        flags.append("Word overlap < 50% (cần suy luận paraphrase / ngữ nghĩa sâu).")
    flag_text = "\n".join(f"- {f}" for f in flags) if flags else "- Không nằm trong vùng bẫy heuristic mạnh."
    return (
        f"### Phân tích đặc trưng cặp câu đầu vào\n"
        f"- **Phủ định ở Hypothesis:** {'Có' if neg else 'Không'} | "
        f"**Word overlap:** `{ov * 100:.1f}%` | "
        f"**Độ dài:** `{len(pw)}` từ (Premise) + `{len(hw)}` từ (Hypothesis)\n"
        f"- **Từ trùng nhau ({len(shared)}):** {', '.join(shared[:18]) or 'không có'}\n"
        f"{flag_text}"
    )


def _maybe_zero_gpu(fn):
    if not os.environ.get("SPACE_ID"):
        return fn
    try:
        import spaces

        return spaces.GPU(duration=30)(fn)
    except Exception:
        return fn


@_maybe_zero_gpu
def predict_all(
    models: dict[str, tuple[torch.nn.Module, Any]],
    premise: str,
    hypothesis: str,
    layer_idx: int = 0,
):
    """Chạy toàn bộ mô hình đang nạp và trả về (bảng, biểu đồ, phân tích, routing, tóm tắt routing)."""
    if not premise.strip() or not hypothesis.strip():
        return [], None, "Vui lòng nhập đủ cả **Premise** và **Hypothesis**.", [], ""
    if not models:
        return (
            [],
            None,
            "**Chưa có checkpoint mô hình nào được nạp.** Kiểm tra `runs/<model>/mnli/seed11/model/` hoặc biến môi trường `HF_MODELS_REPO`.",
            [],
            "",
        )

    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[list[Any]] = []
    probs_map: dict[str, list[float]] = {}
    lat_map: dict[str, float] = {}
    routing_tokens: list[tuple[str, str]] = []
    routing_md = "_Chưa nạp MoEBERT nên chưa có bản đồ Expert Routing._"

    for name in MODEL_ORDER:
        if name not in models:
            continue
        model, tokenizer = models[name]
        if next(model.parameters()).device != run_device:
            model.to(run_device)
        device = run_device
        max_len = MAX_LEN.get(name, 128)
        padding = "max_length" if name in MAX_LEN else False
        enc = tokenizer(premise, hypothesis, truncation=True, max_length=max_len, padding=padding, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items() if k in tokenizer.model_input_names}

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(**enc).logits[0].float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0

        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        pred_label = LABELS[int(torch.tensor(probs).argmax().item())]
        probs_map[name] = probs
        lat_map[name] = ms
        rows.append([name, pred_label, *[round(p, 3) for p in probs], round(ms, 1), _param_summary(model)])

        if name == "moebert":
            routing_tokens, routing_md = _moebert_routing(model, tokenizer, premise, hypothesis, layer_idx)

    fig = _make_charts(probs_map, lat_map)
    analysis_md = _input_analysis_md(premise, hypothesis)
    return rows, fig, analysis_md, routing_tokens, routing_md


def _error_catalog() -> dict[str, Path]:
    common = _load_common()
    err_dir = results_dir(common) / "error"
    if not err_dir.exists():
        return {}
    catalog: dict[str, Path] = {}
    for p in sorted(err_dir.glob("examples_*.jsonl")):
        label = ERROR_GROUP_LABELS.get(p.name, p.stem)
        catalog[label] = p
    return catalog


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return []
    return rows


def _format_error_item(catalog: dict[str, Path], group_label: str, idx: int) -> tuple[str, str, str]:
    path = catalog.get(group_label)
    if not path:
        return "_Không tìm thấy file ví dụ lỗi._", "", ""
    rows = _read_jsonl(path)
    if not rows:
        return "_File không có ví dụ nào._", "", ""
    pos = max(0, min(int(idx), len(rows) - 1))
    r = rows[pos]
    preds = " | ".join(
        f"**{m}:** `{r[f'pred_{m}']}`" for m in MODEL_ORDER if f"pred_{m}" in r
    )
    detail = (
        f"### Mẫu #{pos + 1}/{len(rows)} (MNLI `idx={r.get('idx')}`)\n"
        f"- **Premise:** {r.get('premise', '')}\n"
        f"- **Hypothesis:** {r.get('hypothesis', '')}\n"
        f"- **Nhãn thật (`gold`):** `{r.get('gold', '')}`\n"
        f"- **Dự đoán:** {preds}\n"
        f"- **Lát cắt:** `{r.get('negation', '')}` | **Overlap:** `{r.get('overlap', '')}`"
    )
    return detail, str(r.get("premise", "")), str(r.get("hypothesis", ""))


def _benchmark_markdown() -> str:
    common = _load_common()
    root = results_dir(common)
    titles = [
        ("main_table.md", "Bảng 1: Độ chính xác trên cùng tập chia (MNLI / QNLI / RTE)"),
        ("reproduce_table.md", "Bảng 2: Đối chiếu với kết quả công bố trong các bài báo gốc"),
        ("cost_table.md", "Bảng 3: Chi phí tính toán & tốc độ suy luận trên cùng GPU Tesla T4"),
    ]
    parts = []
    for fname, title in titles:
        p = root / fname
        body = p.read_text(encoding="utf-8").strip() if p.exists() else "_Chưa có tệp kết quả._"
        parts.append(f"### {title}\n\n{body}")
    return "\n\n---\n\n".join(parts)


def build_app(models: dict[str, tuple[torch.nn.Module, Any]] | None = None):
    import gradio as gr

    loaded = load_models() if models is None else models
    loaded_names = ", ".join(loaded.keys()) if loaded else "chưa nạp mô hình nào"
    device_name = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    catalog = _error_catalog()
    group_choices = list(catalog.keys())
    default_group = group_choices[0] if group_choices else None
    init_detail, init_p, init_h = _format_error_item(catalog, default_group, 0) if default_group else ("_Chưa có dữ liệu lỗi._", "", "")

    headers = ["Mô hình", "Dự đoán", "P(entailment)", "P(neutral)", "P(contradiction)", "Độ trễ (ms)", "Tham số/token"]

    with gr.Blocks(title="NLI Benchmark Demo: BERT vs DeBERTa vs FNet vs MoEBERT") as app:
        gr.Markdown(
            f"# NLI Architecture Benchmark — Demo So Sánh Mô Hình\n"
            f"**Mô hình đang nạp (MNLI seed 11):** `{loaded_names}` | **Thiết bị:** `{device_name}`"
        )

        with gr.Tabs(selected=0) as tabs:
            # --- TAB 1: LIVE INFERENCE ---
            with gr.Tab("1. Dự đoán & MoEBERT Routing", id=0):
                with gr.Row():
                    premise = gr.Textbox(label="Tiền đề (Premise)", lines=3, value=EXAMPLES[0][0])
                    hypothesis = gr.Textbox(label="Giả thuyết (Hypothesis)", lines=3, value=EXAMPLES[0][1])
                with gr.Row():
                    layer_slider = gr.Slider(
                        minimum=0,
                        maximum=11,
                        step=1,
                        value=0,
                        label="Tầng Transformer xem định tuyến MoEBERT (Layer 0–11)",
                    )
                    run_btn = gr.Button("Dự đoán & Phân tích", variant="primary")

                table_out = gr.Dataframe(headers=headers, interactive=False, label="Kết quả dự đoán song song")
                plot_out = gr.Plot(label="Biểu đồ xác suất & độ trễ")
                analysis_out = gr.Markdown()

                gr.Markdown("### Bản đồ định tuyến Token → Expert của MoEBERT (`hash-random`)")
                routing_summary_out = gr.Markdown()
                routing_out = gr.HighlightedText(
                    label="Mỗi token chỉ đi qua đúng 1 trong 4 Expert (768 chiều, 512 neuron dùng chung)",
                    color_map=EXPERT_COLORS,
                    combine_adjacent=False,
                )

                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[premise, hypothesis],
                    label="Ví dụ thử nhanh (phủ định, đảo vai, paraphrase overlap thấp, phủ định kép)",
                )

                run_btn.click(
                    fn=lambda p, h, l: predict_all(loaded, p, h, l),
                    inputs=[premise, hypothesis, layer_slider],
                    outputs=[table_out, plot_out, analysis_out, routing_out, routing_summary_out],
                )
                layer_slider.change(
                    fn=lambda p, h, l: predict_all(loaded, p, h, l),
                    inputs=[premise, hypothesis, layer_slider],
                    outputs=[table_out, plot_out, analysis_out, routing_out, routing_summary_out],
                )

            # --- TAB 2: ERROR EXPLORER ---
            with gr.Tab("2. Khám phá lỗi thực tế (MNLI)", id=1):
                gr.Markdown("Duyệt trực tiếp các mẫu lỗi thực tế trích từ `results/error/examples_*.jsonl` (9.815 mẫu MNLI dev-m).")
                with gr.Row():
                    err_group = gr.Dropdown(choices=group_choices, value=default_group, label="Nhóm lỗi")
                    err_idx = gr.Slider(minimum=0, maximum=29, step=1, value=0, label="Chọn mẫu (0–29)")
                err_detail = gr.Markdown(value=init_detail)
                hidden_p = gr.State(value=init_p)
                hidden_h = gr.State(value=init_h)
                send_btn = gr.Button("Đưa mẫu này sang Tab 1 chạy thử", variant="primary")

                def _on_pick(group, idx):
                    return _format_error_item(catalog, group, idx)

                err_group.change(fn=_on_pick, inputs=[err_group, err_idx], outputs=[err_detail, hidden_p, hidden_h])
                err_idx.change(fn=_on_pick, inputs=[err_group, err_idx], outputs=[err_detail, hidden_p, hidden_h])

                def _send_to_tab1(p_val, h_val, l_val):
                    res = predict_all(loaded, p_val, h_val, l_val)
                    return (p_val, h_val, gr.Tabs(selected=0), *res)

                send_btn.click(
                    fn=_send_to_tab1,
                    inputs=[hidden_p, hidden_h, layer_slider],
                    outputs=[premise, hypothesis, tabs, table_out, plot_out, analysis_out, routing_out, routing_summary_out],
                )

            # --- TAB 3: BENCHMARK & NGUỒN ---
            with gr.Tab("3. Bảng Benchmark & Nguồn", id=2):
                gr.Markdown(_benchmark_markdown())
                tradeoff_path = results_dir(_load_common()) / "tradeoff.png"
                if tradeoff_path.exists():
                    gr.Image(value=str(tradeoff_path), label="Biểu đồ Trade-off & Biên Pareto (MNLI-m)")
                gr.Markdown("---\n" + ATTRIBUTION_MD)

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Demo Gradio 3 Tab so sánh dự đoán NLI.")
    p.add_argument("--share", action="store_true", help="Tạo link công khai tạm thời")
    p.add_argument("--port", type=int, default=7860, help="Cổng chạy cục bộ")
    args = p.parse_args(argv)

    try:
        import gradio  # noqa: F401
    except ImportError as e:
        raise SystemExit("Thiếu gradio. Cài bằng: uv sync --extra demo") from e

    app = build_app()
    app.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
