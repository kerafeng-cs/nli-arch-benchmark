"""Fine-tune một lần chạy (model, task, seed) và ghi kết quả vào runs/<model>/<task>/seed<k>/.

Ví dụ:
    uv run nli-train --config configs/bert_rte.yaml --seed 11 --lr 2e-5
    uv run nli-train --config configs/bert_rte.yaml --seed 11 --lr 2e-5 --epochs 1 --tag smoke

Mỗi thư mục run gồm:
    metrics.json                    accuracy dev nội bộ + test, thời gian, bộ nhớ, số tham số
    predictions/<test>.jsonl        {idx, label, pred, probs} cho từng mẫu test (Phase 6 cần)
    config.yaml                     config đã áp dụng (sau khi ghi đè bằng tham số dòng lệnh)
    env.txt                         GPU, CUDA, phiên bản thư viện
    model/                          (khi --save-model) checkpoint để làm teacher / demo / đo chi phí
"""

from nli_bench.common import force_single_gpu

force_single_gpu()

import argparse  # noqa: E402
import copy  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from nli_bench.common import env_info, load_config, resolve, runs_dir, write_json, write_yaml  # noqa: E402
from nli_bench.data import load_task, make_collator, tokenize_task  # noqa: E402
from nli_bench.modeling import (  # noqa: E402
    convert_bert_to_moe,
    load_hf_classifier,
    load_or_compute_importance,
    load_tokenizer,
    model_path,
)


class DistillTrainer(Trainer):
    """Trainer cho MoEBERT: loss = CE + lambda * (sum_l MSE(H_l^s, H_l^t) + KL hai chiều)."""

    def __init__(self, *args, teacher: torch.nn.Module, distill_lambda: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher.to(self.args.device)
        self.teacher.eval()
        self.distill_lambda = distill_lambda

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if not model.training:
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        outputs = model(**inputs, output_hidden_states=True)
        teacher_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        use_amp = self.args.fp16 and self.args.device.type == "cuda"
        with torch.no_grad(), torch.autocast(device_type=self.args.device.type, dtype=torch.float16, enabled=use_amp):
            t_out = self.teacher(**teacher_inputs, output_hidden_states=True)

        mse = sum(
            F.mse_loss(hs.float(), ht.float())
            for hs, ht in zip(outputs.hidden_states, t_out.hidden_states)
        )
        log_ps = F.log_softmax(outputs.logits.float(), dim=-1)
        log_pt = F.log_softmax(t_out.logits.float(), dim=-1)
        kl = 0.5 * (
            F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean")
            + F.kl_div(log_pt, log_ps, log_target=True, reduction="batchmean")
        )
        loss = outputs.loss + self.distill_lambda * (mse + kl)
        return (loss, outputs) if return_outputs else loss


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune một lần chạy (model, task, seed).")
    p.add_argument("--config", required=True, help="vd. configs/bert_rte.yaml")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--lr", type=float, help="ghi đè train.lr trong config")
    p.add_argument("--epochs", type=float, help="ghi đè train.epochs")
    p.add_argument("--max-steps", type=int, default=-1, help="dừng sau N bước (để chạy thử nhanh)")
    p.add_argument("--train-subset", type=int, help="chỉ train trên N mẫu (dùng khi dò LR)")
    p.add_argument("--run-dir", help="ghi đè thư mục kết quả")
    p.add_argument("--tag", help="hậu tố thư mục run, vd. smoke -> seed11_smoke")
    p.add_argument("--dev-only", action="store_true", help="chỉ đánh giá trên dev nội bộ (dùng khi dò LR)")
    p.add_argument("--save-model", action="store_true", help="lưu checkpoint vào <run>/model")
    p.add_argument("--force", action="store_true", help="chạy lại kể cả khi đã có metrics.json")
    return p.parse_args(argv)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def evaluate_split(trainer: Trainer, ds_tok, ds_raw, name: str, pred_path: Path | None) -> float:
    out = trainer.predict(ds_tok, metric_key_prefix=name)
    logits = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
    preds = logits.argmax(axis=-1)
    labels = np.asarray(list(ds_raw["label"]), dtype=np.int64)
    acc = float((preds == labels).mean() * 100.0)
    if pred_path is not None:
        probs = softmax_np(logits.astype(np.float64))
        idxs = list(ds_raw["idx"]) if "idx" in ds_raw.column_names else list(range(len(ds_raw)))
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with open(pred_path, "w", encoding="utf-8") as f:
            for i in range(len(preds)):
                row = {
                    "idx": int(idxs[i]),
                    "label": int(labels[i]),
                    "pred": int(preds[i]),
                    "probs": [round(float(x), 6) for x in probs[i]],
                }
                f.write(json.dumps(row) + "\n")
    return acc


def run(cfg: dict[str, Any], args: argparse.Namespace) -> Path:
    common = cfg["common"]
    mcfg = cfg["model"]
    tcfg = cfg["train"]
    task = cfg["task"]
    name = mcfg["name"]

    lr = args.lr if args.lr is not None else tcfg.get("lr")
    if lr is None:
        raise SystemExit(
            f"{cfg['config_path']}: train.lr đang để trống (cần dò LR). "
            f"Chạy `uv run nli-sweep --config {cfg['config_path']}` hoặc truyền --lr."
        )
    epochs = args.epochs if args.epochs is not None else float(tcfg["epochs"])

    if args.run_dir:
        run_dir = resolve(args.run_dir)
    else:
        sub = f"seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
        run_dir = runs_dir(common) / name / task / sub
    if (run_dir / "metrics.json").exists() and not args.force:
        print(f"[train] Bỏ qua {run_dir}: đã có metrics.json (dùng --force để chạy lại)")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    wall_t0 = time.time()

    set_seed(args.seed)
    td = load_task(task, common, extra_subset=args.train_subset)
    num_labels = td.spec.num_labels
    max_len = int(tcfg["max_len"])
    pad_to_max = bool(tcfg.get("pad_to_max_length", False))
    use_cuda = torch.cuda.is_available()
    fp16 = bool(tcfg.get("fp16", True)) and use_cuda
    if not use_cuda:
        print("[train] CẢNH BÁO: không có GPU, chạy trên CPU sẽ rất chậm")

    extra_metrics: dict[str, Any] = {}
    teacher = None
    if mcfg["type"] == "hf":
        path = model_path(mcfg)
        tokenizer = load_tokenizer(path)
        model = load_hf_classifier(path, num_labels, mcfg.get("kwargs"))
        tok = tokenize_task(td, tokenizer, max_len, include_tests=not args.dev_only)
    elif mcfg["type"] == "moebert":
        mo = cfg["moebert"]
        teacher_dir = resolve(mo["teacher"].format(task=task))
        if not (teacher_dir / "config.json").exists():
            raise SystemExit(
                f"Chưa có teacher {teacher_dir}. Chạy BERT-base trước:\n"
                f"  uv run nli-sweep --config configs/bert_{task}.yaml"
            )
        tokenizer = load_tokenizer(teacher_dir)
        teacher = AutoModelForSequenceClassification.from_pretrained(str(teacher_dir))
        if teacher.config.model_type != "bert":
            raise SystemExit(f"Teacher phải là BERT, nhận được {teacher.config.model_type}")
        tok = tokenize_task(td, tokenizer, max_len, include_tests=not args.dev_only)

        imp_path = runs_dir(common) / name / task / f"importance_n{len(tok['train'])}.pt"
        scores, imp_info = load_or_compute_importance(teacher, tok["train"], tokenizer, imp_path, mo, fp16)
        extra_metrics.update(imp_info)
        extra_metrics["teacher_dir"] = str(teacher_dir)
        model = convert_bert_to_moe(
            copy.deepcopy(teacher),
            scores,
            num_experts=int(mo["num_experts"]),
            expert_dim=int(mo["expert_dim"]),
            share=int(mo["share"]),
            expert_dropout=float(mo["expert_dropout"]),
            hash_seed=int(mo.get("hash_seed", 0)),
        )
        for p in teacher.parameters():
            p.requires_grad_(False)
    else:
        raise SystemExit(f"model.type không hợp lệ: {mcfg['type']}")

    batch_size = int(tcfg["batch_size"])
    grad_accum = int(tcfg.get("grad_accum", 1))
    if batch_size % grad_accum:
        raise SystemExit("train.batch_size phải chia hết cho train.grad_accum")

    training_args = TrainingArguments(
        output_dir=str(run_dir / "_trainer"),
        per_device_train_batch_size=batch_size // grad_accum,
        per_device_eval_batch_size=int(tcfg.get("eval_batch_size", 64)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(lr),
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.0)),
        warmup_steps=int(tcfg.get("warmup_steps", 0)),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
        adam_epsilon=float(tcfg.get("adam_epsilon", 1e-8)),
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        fp16=fp16,
        seed=args.seed,
        data_seed=args.seed,
        logging_steps=50,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
        dataloader_num_workers=2,
        # NLI_DISABLE_TQDM=1 (notebook Kaggle): tắt thanh tiến trình, chỉ in loss mỗi 50 bước cho log gọn
        disable_tqdm=os.environ.get("NLI_DISABLE_TQDM") == "1",
    )
    collator = make_collator(tokenizer, max_len, pad_to_max)
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tok["train"],
        data_collator=collator,
        processing_class=tokenizer,
    )
    if teacher is not None:
        trainer = DistillTrainer(teacher=teacher, distill_lambda=float(cfg["moebert"]["distill_lambda"]), **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train()
    peak_train_gb = torch.cuda.max_memory_allocated() / 1024**3 if use_cuda else None

    metrics: dict[str, Any] = {
        "model": name,
        "task": task,
        "seed": args.seed,
        "lr": float(lr),
        "epochs": epochs,
        "batch_size": batch_size,
        "max_len": max_len,
        "pad_to_max_length": pad_to_max,
        "fp16": fp16,
        "n_train": len(tok["train"]),
        "n_dev": len(tok["dev"]),
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_runtime_s": train_out.metrics.get("train_runtime"),
        "train_samples_per_second": train_out.metrics.get("train_samples_per_second"),
        "train_loss": train_out.metrics.get("train_loss"),
        "peak_mem_train_gb": peak_train_gb,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        **extra_metrics,
    }
    if hasattr(model, "num_params_per_token"):
        metrics["n_params_per_token"] = model.num_params_per_token()

    metrics["dev_acc"] = evaluate_split(trainer, tok["dev"], td.dev, "dev", None)
    if not args.dev_only:
        for test_name, ds_raw in td.tests.items():
            acc = evaluate_split(trainer, tok[test_name], ds_raw, test_name, run_dir / "predictions" / f"{test_name}.jsonl")
            metrics[f"{test_name}_acc"] = acc

    if args.save_model:
        model_dir = run_dir / "model"
        model.save_pretrained(str(model_dir))  # HF model hoặc MoEBERT wrapper đều có hàm này
        tokenizer.save_pretrained(str(model_dir))
        metrics["model_dir"] = str(model_dir)

    resolved = {k: v for k, v in cfg.items() if k not in ("common",)}
    resolved["applied"] = {
        "seed": args.seed,
        "lr": float(lr),
        "epochs": epochs,
        "train_subset": args.train_subset,
        "max_steps": args.max_steps,
    }
    resolved["common"] = common
    write_yaml(run_dir / "config.yaml", resolved)
    with open(run_dir / "env.txt", "w", encoding="utf-8") as f:
        for k, v in env_info().items():
            f.write(f"{k}: {v}\n")
    metrics["wall_time_s"] = time.time() - wall_t0  # gồm cả nạp dữ liệu, tokenize, đánh giá, lưu model
    write_json(run_dir / "metrics.json", metrics)  # ghi cuối cùng: có file này nghĩa là run đã xong
    shutil.rmtree(run_dir / "_trainer", ignore_errors=True)

    summary = {k: round(v, 2) for k, v in metrics.items() if k.endswith("_acc")}
    print(f"[train] Xong {run_dir}: {summary}")

    del trainer, model, teacher
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return run_dir


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    t0 = time.time()
    run(cfg, args)
    print(f"[train] Tổng thời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
