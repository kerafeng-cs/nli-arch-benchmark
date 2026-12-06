"""Demo Gradio: nhập tiền đề và giả thuyết, xem dự đoán của mọi checkpoint MNLI seed 11 cạnh nhau.

    uv sync --extra demo
    uv run nli-demo              # mở http://127.0.0.1:7860
    uv run nli-demo --share      # tạo link công khai tạm thời (Colab)
"""

from nli_bench.common import force_single_gpu

force_single_gpu()

import argparse  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from nli_bench.common import MODEL_ORDER, load_yaml, runs_dir  # noqa: E402
from nli_bench.modeling import load_any_classifier  # noqa: E402

LABELS = ("entailment", "neutral", "contradiction")
MAX_LEN = {"fnet": 512}  # FNet cần pad cố định 512 như lúc train

EXAMPLES = [
    ["The cat sat on the mat all afternoon.", "The cat was sitting.", ],
    ["The cat sat on the mat all afternoon.", "The cat did not sit anywhere.", ],
    ["The doctor called the lawyer before the meeting.", "The lawyer called the doctor before the meeting.", ],
    ["Several students passed the exam on their first try.", "Every student failed the exam.", ],
    ["She bought a new laptop last week.", "She owns a computer that she likes.", ],
]


def load_models() -> dict[str, tuple]:
    common = load_yaml("configs/common.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for name in MODEL_ORDER:
        model_dir = runs_dir(common) / name / "mnli" / "seed11" / "model"
        if not model_dir.exists():
            print(f"[demo] Bỏ qua {name}: chưa có {model_dir}")
            continue
        model, tokenizer = load_any_classifier(model_dir, num_labels=3)
        models[name] = (model.to(device).eval(), tokenizer)
        print(f"[demo] Đã nạp {name}")
    if not models:
        raise SystemExit("Chưa có checkpoint MNLI seed 11 nào. Chạy các sweep MNLI trước.")
    return models


def predict(models: dict[str, tuple], premise: str, hypothesis: str):
    rows = []
    for name, (model, tokenizer) in models.items():
        max_len = MAX_LEN.get(name, 128)
        padding = "max_length" if name in MAX_LEN else False
        enc = tokenizer(premise, hypothesis, truncation=True, max_length=max_len, padding=padding, return_tensors="pt")
        enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items() if k in tokenizer.model_input_names}
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(**enc).logits[0].float()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        rows.append([name, LABELS[int(torch.tensor(probs).argmax())], *[round(p, 3) for p in probs], round(ms, 1)])
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Demo Gradio so sánh dự đoán NLI.")
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args(argv)

    try:
        import gradio as gr
    except ImportError as e:
        raise SystemExit("Thiếu gradio. Cài bằng: uv sync --extra demo") from e

    models = load_models()
    headers = ["model", "dự đoán", "P(entailment)", "P(neutral)", "P(contradiction)", "ms"]

    with gr.Blocks(title="NLI: DeBERTa vs FNet vs MoEBERT vs BERT") as app:
        gr.Markdown("## So sánh dự đoán NLI\nCác checkpoint fine-tune trên MNLI (seed 11).")
        with gr.Row():
            premise = gr.Textbox(label="Tiền đề (premise)", lines=3)
            hypothesis = gr.Textbox(label="Giả thuyết (hypothesis)", lines=3)
        button = gr.Button("Dự đoán", variant="primary")
        table = gr.Dataframe(headers=headers, interactive=False)
        button.click(lambda a, b: predict(models, a, b), inputs=[premise, hypothesis], outputs=table)
        gr.Examples(EXAMPLES, inputs=[premise, hypothesis])
    app.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
