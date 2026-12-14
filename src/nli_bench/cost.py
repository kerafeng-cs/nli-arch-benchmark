"""Phase 5: đo chi phí của 4 mô hình trên cùng một máy.

    uv run nli-cost                     # cả 4 mô hình
    uv run nli-cost --models fnet moebert

Dùng checkpoint MNLI seed 11 (runs/<model>/mnli/seed11/model). Chưa có thì đo trên checkpoint
pretrained (BERT/DeBERTa/FNet) hoặc khung MoEBERT dựng từ BERT-base — số tham số, FLOPs và tốc độ
không phụ thuộc trọng số đã train, nhưng file kết quả sẽ ghi rõ `weights: untrained`.

Đo:
    n_params, n_params_per_token (MoEBERT)
    GFLOPs mỗi mẫu (forward) ở 128 và 512 token — FlopCounterMode; FFT của FNet cộng tay nếu bộ đếm bỏ sót
    Thông lượng GPU (mẫu/s) trên MNLI dev-m: (a) độ dài mô hình thực dùng khi train, (b) cố định 128 cho mọi mô hình
    Bộ nhớ GPU đỉnh khi suy luận
    Độ trễ CPU (ms/mẫu), batch 1, 128 token
Kết quả: results/cost/<model>.json
"""

from nli_bench.common import force_single_gpu

force_single_gpu()

import argparse  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from transformers import BertForSequenceClassification  # noqa: E402

from nli_bench.common import MODEL_ORDER, env_info, load_config, results_dir, runs_dir, write_json  # noqa: E402
from nli_bench.data import load_task, make_collator, tokenize_dataset  # noqa: E402
from nli_bench.modeling import (  # noqa: E402
    MoEBertForSequenceClassification,
    convert_bert_to_moe,
    load_any_classifier,
    load_hf_classifier,
    load_tokenizer,
    model_path,
)


def load_for_cost(cfg: dict[str, Any]):
    name = cfg["model"]["name"]
    ft_dir = runs_dir(cfg["common"]) / name / "mnli" / "seed11" / "model"
    if ft_dir.exists():
        model, tokenizer = load_any_classifier(ft_dir, num_labels=3)
        return model, tokenizer, "fine-tuned (mnli seed11)"

    if cfg["model"]["type"] == "hf":
        path = model_path(cfg["model"])
        return load_hf_classifier(path, 3, cfg["model"].get("kwargs")), load_tokenizer(path), "untrained"

    # MoEBERT chưa train: dựng khung từ BERT-base pretrained, chỉ để đo cấu trúc
    bert_cfg = load_config("configs/bert_mnli.yaml")
    path = model_path(bert_cfg["model"])
    bert = BertForSequenceClassification.from_pretrained(path, num_labels=3)
    mo = cfg["moebert"]
    model = convert_bert_to_moe(
        bert,
        importance=None,
        num_experts=int(mo["num_experts"]),
        expert_dim=int(mo["expert_dim"]),
        share=int(mo["share"]),
        expert_dropout=float(mo["expert_dropout"]),
        hash_seed=int(mo.get("hash_seed", 0)),
    )
    return model, load_tokenizer(path), "untrained"


def synthetic_inputs(tokenizer, model, seq_len: int, batch: int, device) -> dict[str, torch.Tensor]:
    vocab = model.config.vocab_size
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(5, vocab - 1, (batch, seq_len), generator=gen)
    inputs = {"input_ids": ids}
    names = set(tokenizer.model_input_names)
    if "attention_mask" in names:
        inputs["attention_mask"] = torch.ones_like(ids)
    if "token_type_ids" in names:
        inputs["token_type_ids"] = torch.zeros_like(ids)
    return {k: v.to(device) for k, v in inputs.items()}


def count_flops(model, tokenizer, seq_len: int, device) -> dict[str, Any]:
    from torch.utils.flop_counter import FlopCounterMode

    inputs = synthetic_inputs(tokenizer, model, seq_len, 1, device)
    counter = FlopCounterMode(display=False)
    # Tắt requires_grad khi đếm: với DeBERTa, FlopCounterMode (module_tracker) gặp view của tham số tạo trong
    # no_grad (rel_embeddings) và báo "Expected gradient function to be set". Bật lại sau khi đếm.
    req = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    try:
        with torch.no_grad(), counter:
            model(**inputs)
    finally:
        for p_, r in zip(model.parameters(), req):
            p_.requires_grad_(r)
    total = counter.get_total_flops()
    ops = counter.get_flop_counts().get("Global", {})
    fft_counted = any("fft" in str(op) for op in ops)

    out = {"gflops_counted": total / 1e9}
    if model.config.model_type == "fnet" and not fft_counted:
        # FFT 2 chiều trên ma trận n×d: ước lượng chuẩn 5·M·log2(M) phép tính cho FFT phức kích thước M = n·d
        m = seq_len * model.config.hidden_size
        fft = 5 * m * math.log2(m) * model.config.num_hidden_layers
        out["gflops_fft_estimated"] = fft / 1e9
        out["fft_formula"] = "5 * (n*d) * log2(n*d) per layer"
        total += fft
    out["gflops"] = total / 1e9
    return out


def make_batches(ds_tok, collator, batch_size: int, device) -> list[dict[str, torch.Tensor]]:
    if "label" in ds_tok.column_names:
        ds_tok = ds_tok.remove_columns(["label"])
    batches = []
    for s in range(0, len(ds_tok), batch_size):
        rows = [ds_tok[i] for i in range(s, min(s + batch_size, len(ds_tok)))]
        batches.append({k: v.to(device) for k, v in collator(rows).items()})
    return batches


def gpu_throughput(model, batches, repeats: int, warmup: int = 3) -> dict[str, float]:
    n = sum(b["input_ids"].shape[0] for b in batches)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b in batches[:warmup]:
            model(**b)
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for b in batches:
                model(**b)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    mean_t = statistics.mean(times)
    return {
        "samples_per_s": n / mean_t,
        "samples_per_s_std": statistics.pstdev([n / t for t in times]),
        "peak_mem_infer_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "n_samples": n,
    }


def cpu_latency(model, tokenizer, raw_test, spec, n: int, threads: int) -> dict[str, float]:
    torch.set_num_threads(threads)
    model = model.to("cpu").float().eval()
    k1, k2 = spec.text_keys
    rows = raw_test.select(range(min(n, len(raw_test))))
    enc = tokenizer(list(rows[k1]), list(rows[k2]), truncation=True, max_length=128, padding="max_length", return_tensors="pt")
    names = set(tokenizer.model_input_names)
    inputs = [{k: enc[k][i : i + 1] for k in enc if k in names} for i in range(len(rows))]
    times = []
    with torch.inference_mode():
        for x in inputs[:10]:
            model(**x)
        for x in inputs:
            t0 = time.perf_counter()
            model(**x)
            times.append((time.perf_counter() - t0) * 1000)
    return {
        "cpu_ms_mean": statistics.mean(times),
        "cpu_ms_p50": statistics.median(times),
        "cpu_threads": threads,
        "cpu_samples": len(times),
    }


def measure(name: str, args) -> dict[str, Any]:
    cfg = load_config(f"configs/{name}_mnli.yaml")
    model, tokenizer, weights = load_for_cost(cfg)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    result: dict[str, Any] = {"model": name, "weights": weights}
    result["n_params"] = sum(p.numel() for p in model.parameters())
    if isinstance(model, MoEBertForSequenceClassification):
        result["n_params_per_token"] = model.num_params_per_token()
    else:
        result["n_params_per_token"] = result["n_params"]

    for seq_len in (128, 512):
        flops = count_flops(model, tokenizer, seq_len, device)
        for k, v in flops.items():
            result[f"{k}_{seq_len}"] = v

    td = load_task("mnli", cfg["common"])
    raw_test = td.tests["test_m"]
    if args.n_samples:
        raw_test = raw_test.select(range(min(args.n_samples, len(raw_test))))

    if device.type == "cuda":
        tcfg = cfg["train"]
        native_len = int(tcfg["max_len"])
        native_pad = bool(tcfg.get("pad_to_max_length", False))
        native = tokenize_dataset(raw_test, td.spec, tokenizer, native_len, "cost native")
        collator = make_collator(tokenizer, native_len, native_pad)
        r = gpu_throughput(model, make_batches(native, collator, args.batch_size, device), args.repeats)
        result.update({f"gpu_native_{k}": v for k, v in r.items()})
        result["gpu_native_seq_len"] = native_len if native_pad else f"dynamic<= {native_len}"

        fixed = tokenize_dataset(raw_test, td.spec, tokenizer, 128, "cost fixed128")
        collator = make_collator(tokenizer, 128, True)
        r = gpu_throughput(model, make_batches(fixed, collator, args.batch_size, device), args.repeats)
        result.update({f"gpu_fixed128_{k}": v for k, v in r.items()})
    else:
        print("[cost] Không có GPU: bỏ qua phần đo thông lượng GPU")

    if not args.skip_cpu:
        result.update(cpu_latency(model, tokenizer, raw_test, td.spec, args.cpu_samples, args.cpu_threads))

    result["env"] = env_info()
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Đo chi phí tính toán của các mô hình.")
    p.add_argument("--models", nargs="*", default=MODEL_ORDER, choices=MODEL_ORDER)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-samples", type=int, default=None, help="giới hạn số mẫu dev-m dùng để đo GPU")
    p.add_argument("--cpu-samples", type=int, default=200)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--skip-cpu", action="store_true")
    args = p.parse_args(argv)

    common = load_config("configs/bert_mnli.yaml")["common"]
    out_dir = results_dir(common) / "cost"
    for name in args.models:
        print(f"[cost] === {name} ===")
        result = measure(name, args)
        write_json(out_dir / f"{name}.json", result)
        brief = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in result.items() if k != "env"}
        print(brief)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[cost] Đã ghi {out_dir}")


if __name__ == "__main__":
    main()
