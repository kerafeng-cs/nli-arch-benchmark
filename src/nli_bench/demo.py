"""Demo Gradio đơn giản cho nli-arch-benchmark (chạy local hoặc Hugging Face Spaces).

    uv sync --extra demo
    uv run nli-demo              # mở http://127.0.0.1:7860
    uv run nli-demo --share      # tạo link công khai tạm thời
"""

from __future__ import annotations

from nli_bench.common import force_single_gpu

force_single_gpu()

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from nli_bench.analyze import overlap_ratio, words  # noqa: E402
from nli_bench.common import MODEL_ORDER, load_yaml, runs_dir  # noqa: E402
from nli_bench.modeling import MoEBertForSequenceClassification, load_any_classifier  # noqa: E402

LABELS = ("entailment", "neutral", "contradiction")
MAX_LEN = {"fnet": 512}  # FNet cần pad cố định 512 như lúc train

EXAMPLES = [
    ["The cat sat on the mat all afternoon.", "The cat was sitting."],
    ["The cat sat on the mat all afternoon.", "The cat did not sit anywhere."],
    ["The doctor called the lawyer before the meeting.", "The lawyer called the doctor before the meeting."],
    ["Candidates must submit a set of fingerprints for review by the FBI.", "People that want the job have to have their fingerprints sent to the FBI."],
    ["She bought a new laptop last week.", "She owns a computer that she likes."],
]

FOOTER_MD = (
    "Nguồn: `bert-base-uncased`, `microsoft/deberta-base`, `google/fnet-base`, "
    "[SimiaoZuo/MoEBERT](https://github.com/SimiaoZuo/MoEBERT) | "
    "Phần nhóm viết: pipeline benchmark `nli_bench`, cài lại MoEBERT (`PyTorch 2.x`) và giao diện demo Gradio."
)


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


def _encode_pair(tokenizer: Any, name: str, premise: str, hypothesis: str, device: torch.device) -> dict[str, torch.Tensor]:
    max_len = MAX_LEN.get(name, 128)
    padding = "max_length" if name in MAX_LEN else False
    enc = tokenizer(premise, hypothesis, truncation=True, max_length=max_len, padding=padding, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items() if k in tokenizer.model_input_names}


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
            model = model.to(device).eval()
            if not os.environ.get("SPACE_ID"):
                with torch.inference_mode():
                    _ = model(**_encode_pair(tokenizer, name, "Warmup premise.", "Warmup hypothesis.", device))
            models[name] = (model, tokenizer)
            print(f"[demo] Đã nạp {name} từ {model_dir}")
        except Exception as exc:
            print(f"[demo] Lỗi nạp {name}: {exc}")

    return models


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


def _similarity_md(premise: str, hypothesis: str) -> str:
    ov = overlap_ratio(premise, hypothesis)
    pw, hw = words(premise), words(hypothesis)
    shared = sorted(set(pw) & set(hw))
    return (
        f"**Độ trùng từ (Word overlap):** `{ov * 100:.1f}%` | "
        f"**Số từ:** `{len(pw)}` (Tiền đề) / `{len(hw)}` (Giả thuyết) | "
        f"**Từ trùng nhau ({len(shared)}):** {', '.join(shared[:15]) or 'không có'}"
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
):
    """Chạy toàn bộ mô hình đang nạp và trả về (bảng kết quả, biểu đồ, độ tương đồng từ)."""
    if not premise.strip() or not hypothesis.strip():
        return [], None, "Vui lòng nhập đủ cả **Tiền đề** và **Giả thuyết**."
    if not models:
        return (
            [],
            None,
            "**Chưa có checkpoint mô hình nào được nạp.** Kiểm tra `runs/<model>/mnli/seed11/model/` hoặc `HF_MODELS_REPO`.",
        )

    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[list[Any]] = []
    probs_map: dict[str, list[float]] = {}
    lat_map: dict[str, float] = {}

    for name in MODEL_ORDER:
        if name not in models:
            continue
        model, tokenizer = models[name]
        if next(model.parameters()).device != run_device:
            model.to(run_device)
        enc = _encode_pair(tokenizer, name, premise, hypothesis, run_device)

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(**enc).logits[0].float()
        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)
        ms = (time.perf_counter() - t0) * 1000.0

        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        pred_label = LABELS[int(torch.tensor(probs).argmax().item())]
        probs_map[name] = probs
        lat_map[name] = ms
        rows.append([name, pred_label, *[round(p, 3) for p in probs], round(ms, 1), _param_summary(model)])

    return rows, _make_charts(probs_map, lat_map), _similarity_md(premise, hypothesis)


def build_app(models: dict[str, tuple[torch.nn.Module, Any]] | None = None):
    import gradio as gr

    loaded = load_models() if models is None else models
    loaded_names = ", ".join(loaded.keys()) if loaded else "chưa nạp mô hình nào"
    device_name = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    headers = ["Mô hình", "Dự đoán", "P(entailment)", "P(neutral)", "P(contradiction)", "Độ trễ (ms)", "Tham số/token"]

    with gr.Blocks(title="NLI Architecture Benchmark — Demo") as app:
        gr.Markdown(
            f"# NLI Architecture Benchmark — Demo So Sánh Mô Hình\n"
            f"**Mô hình đang nạp (MNLI seed 11):** `{loaded_names}` | **Thiết bị:** `{device_name}`"
        )
        with gr.Row():
            premise = gr.Textbox(label="Tiền đề (Premise)", lines=3, value=EXAMPLES[0][0])
            hypothesis = gr.Textbox(label="Giả thuyết (Hypothesis)", lines=3, value=EXAMPLES[0][1])

        run_btn = gr.Button("Dự đoán", variant="primary")
        similarity_out = gr.Markdown()
        table_out = gr.Dataframe(headers=headers, interactive=False, label="Kết quả dự đoán song song")
        plot_out = gr.Plot(label="Biểu đồ xác suất & độ trễ")

        gr.Examples(
            examples=EXAMPLES,
            inputs=[premise, hypothesis],
            label="Ví dụ thử nhanh",
        )
        gr.Markdown("---\n" + FOOTER_MD)

        run_btn.click(
            fn=lambda p, h: predict_all(loaded, p, h),
            inputs=[premise, hypothesis],
            outputs=[table_out, plot_out, similarity_out],
        )

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Demo Gradio đơn giản so sánh dự đoán NLI.")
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
