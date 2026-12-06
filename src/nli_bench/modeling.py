"""Nạp mô hình: BERT / DeBERTa / FNet qua Hugging Face, và MoEBERT (nhóm tự cài lại theo paper).

MoEBERT (Zuo et al., NAACL 2022) gồm 3 bước, cài trong file này:
    1. Teacher: BERT-base đã fine-tune trên task (lấy từ Phase 1).
    2. Importance score cho từng neuron FFN (Eq. 4): khai triển Taylor bậc 1 của loss
       khi bỏ neuron j, cộng trị tuyệt đối qua dữ liệu train.
    3. Tách FFN (3072 chiều) thành N expert × d_e chiều: top-`share` neuron dùng chung
       cho mọi expert, phần còn lại chia lần lượt (round-robin) theo thứ hạng importance,
       neuron kém quan trọng nhất bị bỏ. Định tuyến bằng hash ngẫu nhiên cố định theo id token.
    Huấn luyện bằng CE + lambda * (sum_l MSE(H_l^s, H_l^t) + KL hai chiều) — xem train.DistillTrainer.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nli_bench.common import read_json, resolve, write_json

# ---------------------------------------------------------------------------
# Hugging Face models
# ---------------------------------------------------------------------------


def model_path(model_cfg: dict[str, Any]) -> str:
    """Thư mục đã tải sẵn trong models/ nếu có, không thì id trên Hub."""
    local = model_cfg.get("local_dir")
    if local and (resolve(local) / "config.json").exists():
        return str(resolve(local))
    print(f"[model] Không thấy {local}, dùng {model_cfg['checkpoint']} từ Hugging Face Hub")
    return model_cfg["checkpoint"]


def load_tokenizer(path: str | Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path))


def _fft2_fp32(x: torch.Tensor) -> torch.Tensor:
    # cuFFT ở fp16 chỉ nhận kích thước là luỹ thừa của 2; hidden 768 không thoả,
    # nên luôn tính FFT ở fp32. Phần còn lại của mô hình vẫn chạy fp16 bình thường.
    return torch.fft.fftn(x.float(), dim=(1, 2))


def patch_fnet_fft(model: nn.Module) -> int:
    """Ép lớp Fourier của FNet tính ở fp32. Trả về số lớp đã vá (0 nếu không phải FNet)."""
    try:
        from transformers.models.fnet.modeling_fnet import FNetBasicFourierTransform
    except ImportError:
        return 0
    n = 0
    for module in model.modules():
        if isinstance(module, FNetBasicFourierTransform) and hasattr(module, "fourier_transform"):
            module.fourier_transform = _fft2_fp32
            n += 1
    return n


def load_hf_classifier(path: str | Path, num_labels: int, model_kwargs: dict[str, Any] | None = None):
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(str(path), num_labels=num_labels, **(model_kwargs or {}))
    model = AutoModelForSequenceClassification.from_pretrained(str(path), config=config)
    n = patch_fnet_fft(model)
    if n:
        print(f"[model] FNet: đã ép {n} lớp Fourier tính FFT ở fp32")
    return model


# ---------------------------------------------------------------------------
# MoEBERT
# ---------------------------------------------------------------------------


class PassThrough(nn.Module):
    """Thay cho BertIntermediate: trả nguyên đầu vào để MoE-FFN nằm gọn trong BertOutput.dense."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class Expert(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, act_fn, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, expert_dim)
        self.act = act_fn
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(expert_dim, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


class HashMoEFFN(nn.Module):
    """FFN gồm N expert; mỗi token chỉ chạy qua 1 expert, chọn bằng bảng hash id-token -> expert."""

    def __init__(self, hidden_size: int, expert_dim: int, num_experts: int, vocab_size: int, act_fn, dropout: float, hash_seed: int):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([Expert(hidden_size, expert_dim, act_fn, dropout) for _ in range(num_experts)])
        generator = torch.Generator().manual_seed(hash_seed)
        self.register_buffer("hash_list", torch.randint(0, num_experts, (vocab_size,), generator=generator))
        self.route_ids: torch.Tensor | None = None  # được wrapper gán trước mỗi forward

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        ids = self.route_ids
        if ids is None or ids.shape != hidden.shape[:2]:
            raise RuntimeError("HashMoEFFN cần route_ids có shape (batch, seq) khớp với hidden states")
        flat = hidden.reshape(-1, hidden.shape[-1])
        route = self.hash_list[ids.reshape(-1)]
        out = None
        for k, expert in enumerate(self.experts):
            idx = (route == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y = expert(flat.index_select(0, idx))
            if out is None:
                out = flat.new_zeros(flat.shape, dtype=y.dtype)
            out.index_copy_(0, idx, y)
        if out is None:  # batch rỗng
            out = torch.zeros_like(flat)
        return out.view(hidden.shape[:-1] + (out.shape[-1],))


class MoEBertForSequenceClassification(nn.Module):
    """Bọc BertForSequenceClassification đã thay FFN bằng HashMoEFFN."""

    main_input_name = "input_ids"

    def __init__(self, inner: nn.Module, meta: dict[str, Any]):
        super().__init__()
        self.inner = inner
        self.config = inner.config
        self.meta = meta

    @property
    def moe_modules(self) -> list[HashMoEFFN]:
        return [m for m in self.inner.modules() if isinstance(m, HashMoEFFN)]

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
    ):
        moe = self.moe_modules
        for m in moe:
            m.route_ids = input_ids
        try:
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
        finally:
            for m in moe:
                m.route_ids = None

    def num_params_per_token(self) -> int:
        """Số tham số một token thực sự đi qua: tổng trừ đi (N-1) expert ở mỗi lớp."""
        total = sum(p.numel() for p in self.parameters())
        unused = 0
        for m in self.moe_modules:
            per_expert = sum(p.numel() for p in m.experts[0].parameters())
            unused += (m.num_experts - 1) * per_expert
        return total - unused

    def save_pretrained(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out_dir / "moebert_model.pt")
        write_json(out_dir / "moebert_config.json", {"bert_config": self.inner.config.to_dict(), **self.meta})

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "MoEBertForSequenceClassification":
        from transformers import BertConfig, BertForSequenceClassification

        model_dir = Path(model_dir)
        saved = read_json(model_dir / "moebert_config.json")
        config = BertConfig.from_dict(saved["bert_config"])
        skeleton = BertForSequenceClassification(config)
        model = convert_bert_to_moe(
            skeleton,
            importance=None,
            num_experts=saved["num_experts"],
            expert_dim=saved["expert_dim"],
            share=saved["share"],
            expert_dropout=saved["expert_dropout"],
            hash_seed=saved["hash_seed"],
        )
        state = torch.load(model_dir / "moebert_model.pt", map_location="cpu")
        model.load_state_dict(state)
        return model


def convert_bert_to_moe(
    cls_model: nn.Module,
    importance: list[torch.Tensor] | None,
    num_experts: int,
    expert_dim: int,
    share: int,
    expert_dropout: float,
    hash_seed: int,
) -> MoEBertForSequenceClassification:
    """Biến BertForSequenceClassification (đã fine-tune) thành MoEBERT. Sửa trực tiếp `cls_model`."""
    from transformers.activations import ACT2FN

    config = cls_model.config
    if config.model_type != "bert":
        raise ValueError(f"MoEBERT chỉ dựng từ BERT, nhận được model_type={config.model_type}")
    inter = config.intermediate_size
    per_expert_own = expert_dim - share
    if not (0 <= share <= expert_dim) or share + num_experts * per_expert_own > inter:
        raise ValueError(
            f"Không đủ neuron: share={share}, {num_experts}×{per_expert_own} riêng > intermediate_size={inter}"
        )
    act_fn = ACT2FN[config.hidden_act] if isinstance(config.hidden_act, str) else config.hidden_act

    layers = cls_model.bert.encoder.layer
    for i, layer in enumerate(layers):
        w1 = layer.intermediate.dense  # Linear(hidden -> inter): weight [inter, hidden]
        w2 = layer.output.dense  # Linear(inter -> hidden): weight [hidden, inter]
        if importance is not None:
            order = torch.argsort(importance[i].float(), descending=True)
        else:
            order = torch.arange(inter)
        shared_idx = order[:share]
        rest = order[share:]

        moe = HashMoEFFN(
            config.hidden_size,
            expert_dim,
            num_experts,
            config.vocab_size,
            act_fn,
            expert_dropout,
            hash_seed=hash_seed * 1000 + i,
        )
        with torch.no_grad():
            for k, expert in enumerate(moe.experts):
                own = rest[k::num_experts][:per_expert_own]
                idx = torch.cat([shared_idx, own])
                expert.fc1.weight.copy_(w1.weight[idx])
                expert.fc1.bias.copy_(w1.bias[idx])
                expert.fc2.weight.copy_(w2.weight[:, idx])
                expert.fc2.bias.copy_(w2.bias)
        moe.to(device=w1.weight.device, dtype=w1.weight.dtype)
        layer.intermediate = PassThrough()
        layer.output.dense = moe

    meta = {
        "num_experts": num_experts,
        "expert_dim": expert_dim,
        "share": share,
        "expert_dropout": expert_dropout,
        "hash_seed": hash_seed,
    }
    return MoEBertForSequenceClassification(cls_model, meta)


def compute_importance(
    teacher: nn.Module,
    train_tok,
    tokenizer,
    batch_size: int = 32,
    max_samples: int | None = None,
    use_fp16: bool = True,
    seed: int = 0,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Eq. 4: I_j = sum_batch | w1_j · grad(w1_j) + w2_j · grad(w2_j) |, cho mọi neuron FFN của mọi lớp.

    Lấy trị tuyệt đối theo batch (không theo từng mẫu) để chạy được trong thời gian hợp lý.
    """
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = use_fp16 and device.type == "cuda"
    model = teacher.to(device)
    model.eval()  # tắt dropout; gradient vẫn được tính

    ds = train_tok
    if max_samples and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))

    layers = model.bert.encoder.layer
    scores = [torch.zeros(layer.intermediate.dense.out_features, device=device) for layer in layers]
    scale = 1024.0 if use_fp16 else 1.0  # loss scaling tĩnh để gradient fp16 không bị tràn dưới
    skipped = 0
    t0 = time.time()
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            out = model(**batch)
        (out.loss.float() * scale).backward()
        batch_scores = []
        finite = True
        for layer in layers:
            w1 = layer.intermediate.dense.weight
            w2 = layer.output.dense.weight
            s = (w1 * w1.grad).sum(dim=1) + (w2 * w2.grad).sum(dim=0)
            if not torch.isfinite(s).all():
                finite = False
                break
            batch_scores.append(s.abs() / scale)
        if finite:
            for l, s in enumerate(batch_scores):
                scores[l] += s.detach().float()
        else:
            skipped += 1
        model.zero_grad(set_to_none=True)
        if step % 200 == 0:
            print(f"[importance] batch {step}/{len(loader)}")
    elapsed = time.time() - t0
    info = {"importance_time_s": elapsed, "importance_samples": len(ds), "importance_skipped_batches": skipped}
    return [s.cpu() for s in scores], info


def load_or_compute_importance(teacher, train_tok, tokenizer, path: Path, mo_cfg: dict[str, Any], use_fp16: bool):
    """Importance dùng chung cho mọi seed của cùng một task: tính một lần, lưu ra file."""
    if path.exists():
        saved = torch.load(path, map_location="cpu")
        print(f"[importance] Dùng lại {path}")
        return saved["scores"], saved["info"]
    print(f"[importance] Tính importance cho {len(train_tok)} mẫu train...")
    scores, info = compute_importance(
        copy.deepcopy(teacher),
        train_tok,
        tokenizer,
        batch_size=int(mo_cfg.get("importance_batch_size", 32)),
        max_samples=mo_cfg.get("importance_max_samples"),
        use_fp16=use_fp16,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scores": scores, "info": info}, path)
    write_json(path.with_suffix(".json"), info)
    return scores, info


def load_any_classifier(model_dir: str | Path, num_labels: int = 3):
    """Nạp checkpoint đã fine-tune do train.py lưu (HF hoặc MoEBERT) cùng tokenizer."""
    model_dir = Path(model_dir)
    tokenizer = load_tokenizer(model_dir)
    if (model_dir / "moebert_config.json").exists():
        return MoEBertForSequenceClassification.from_pretrained(model_dir), tokenizer
    return load_hf_classifier(model_dir, num_labels), tokenizer
