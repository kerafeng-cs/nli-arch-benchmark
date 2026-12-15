# nli-arch-benchmark

Reproduce và so sánh ba kiến trúc encoder cho bài toán suy luận ngôn ngữ tự nhiên (NLI): **DeBERTa-base**, **FNet-base**, **MoEBERT**, cùng baseline **BERT-base**, trên **RTE**, **QNLI** và **MNLI** (GLUE). Mọi mô hình dùng chung một cách chia dữ liệu, một độ đo (accuracy), một GPU và một pipeline. Repo đo cả accuracy, chi phí tính toán và phân tích lỗi.

## Kết quả

Accuracy (%) trên validation chính thức của GLUE; RTE trung bình ± độ lệch chuẩn qua 5 seed, QNLI qua 3 seed, MNLI 1 seed (11). Nguồn: [results/main_table.md](results/main_table.md), so với số công bố trong paper: [results/reproduce_table.md](results/reproduce_table.md).

| Mô hình | RTE | QNLI | MNLI-m | MNLI-mm |
| --- | --- | --- | --- | --- |
| BERT-base | 70.11 ± 3.37 | 91.27 ± 0.14 | 84.14 | 84.65 |
| DeBERTa-base | **73.65 ± 5.31** | **93.34 ± 0.13** | **88.47** | **88.44** |
| FNet-base | 54.87 ± 5.16 | 83.18 ± 0.60 | 76.63 | 76.64 |
| MoEBERT | 65.42 ± 0.30 | 90.96 ± 0.11 | 84.03 | 84.38 |

Chi phí đo trên cùng một GPU Tesla T4, dùng checkpoint MNLI seed 11. Bảng đầy đủ: [results/cost_table.md](results/cost_table.md).

| Mô hình | Tham số (M) | Tham số / token (M) | GFLOPs @128 | Thời gian train MNLI (phút) | Thông lượng GPU @128 (mẫu/s) | Độ trễ CPU (ms/mẫu) |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base | 109.5 | 109.5 | 22.35 | 81.7 | 525.3 | 146.4 |
| DeBERTa-base | 139.2 | 139.2 | 30.80 | 148.5 | 312.0 | 211.6 |
| FNet-base | 82.9 | 82.9 | 14.75 | 560.0 | 339.0 | 101.2 |
| MoEBERT | 109.5 | 67.0 | 11.48 | 166.4 (271.7 tính cả teacher + importance) | 794.3 | 122.0 |

FNet train MNLI lâu vì mọi câu được pad cố định 512 token (xem Ghi chú kỹ thuật).

![Accuracy MNLI-m theo chi phí suy luận](results/tradeoff.png)

Phân tích lỗi trên MNLI dev-matched (theo phủ định, trùng từ vựng, độ dài, thể loại văn bản, ma trận nhầm lẫn, mức đồng thuận giữa các mô hình): [results/error/](results/error/). Báo cáo lỗi riêng cho FNet trên cả 3 task: [results/error_report/fnet/report.md](results/error_report/fnet/report.md). Kết quả từng lần chạy (metrics, config, môi trường, dự đoán): [runs/](runs/).

## Cấu trúc

```
nli-arch-benchmark/
├── configs/              1 file YAML cho mỗi cặp (model, task) + common.yaml dùng chung
├── src/nli_bench/        toàn bộ code
│   ├── data.py           nạp GLUE, tách dev nội bộ, tokenize
│   ├── modeling.py       nạp BERT/DeBERTa/FNet (HF), cài lại MoEBERT
│   ├── train.py          một lần chạy (model, task, seed)
│   ├── sweep.py          dò LR (nếu cần) + chạy đủ seed của một config
│   ├── cost.py           đo tham số, FLOPs, thông lượng GPU, độ trễ CPU
│   ├── analyze.py        bảng kết quả, hình trade-off, phân tích lỗi
│   ├── stats.py          thống kê độ dài câu (Phase 0)
│   ├── download.py       tải checkpoint + dữ liệu
│   └── demo.py           demo Gradio
├── scripts/run_all.sh    chạy hết theo đúng thứ tự
├── kaggle/               notebook chạy trên Kaggle (tự dừng trước giới hạn 12 giờ, chạy tiếp qua nhiều phiên)
├── models/               checkpoint pretrained (tải về, không commit)
├── data/                 GLUE (tải về, không commit)
├── splits/               index dev nội bộ / tập con (sinh tự động, NÊN commit)
├── runs/<model>/<task>/seed<k>/   kết quả từng lần chạy
└── results/              bảng, hình, phân tích lỗi
```

## 1. Cài đặt

Cần GPU NVIDIA (Colab T4, Kaggle T4/P100 đều được) và [uv](https://docs.astral.sh/uv/).

```bash
# cài uv (Linux / Colab / Kaggle)
curl -LsSf https://astral.sh/uv/install.sh | sh     # hoặc: pip install uv

cd nli-arch-benchmark
uv sync                  # tạo .venv và cài mọi thư viện (lần đầu mất vài phút vì torch nặng)
uv sync --extra demo     # nếu muốn chạy demo Gradio
```

Mọi lệnh bên dưới chạy **từ thư mục gốc repo**.

## 2. Tải checkpoint và dữ liệu

```bash
uv run nli-download                 # 3 checkpoint + RTE, QNLI, MNLI
uv run nli-download --with-genre    # (tuỳ chọn) thêm MultiNLI gốc để phân tích lỗi theo thể loại
```

Nếu muốn tự tải tay, đặt đúng vào các thư mục sau:

| Thành phần | Nguồn | Đặt vào |
| --- | --- | --- |
| BERT-base | [`bert-base-uncased`](https://huggingface.co/bert-base-uncased) | `models/bert-base-uncased/` (config.json, model.safetensors, vocab.txt, tokenizer*.json) |
| DeBERTa-base | [`microsoft/deberta-base`](https://huggingface.co/microsoft/deberta-base) | `models/deberta-base/` (config.json, pytorch_model.bin, vocab.json, merges.txt, tokenizer_config.json) |
| FNet-base | [`google/fnet-base`](https://huggingface.co/google/fnet-base) | `models/fnet-base/` (config.json, pytorch_model.bin, spiece.model, ...) |
| MoEBERT | không có checkpoint | được dựng từ BERT-base đã fine-tune (Phase 4) |
| GLUE | [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) | `data/glue/{rte,qnli,mnli}/` (định dạng `datasets.save_to_disk`) |

Thiếu thư mục nào thì code tự tải thẳng từ Hugging Face Hub (cần mạng).

## 3. Phase 0: kiểm tra trước khi chạy thật

```bash
uv run nli-stats      # tỉ lệ cặp câu bị cắt ở 128/256/512 token -> results/length_stats.csv

# chạy thử 1 epoch, kết quả ghi vào runs/bert/rte/seed11_smoke/
uv run nli-train --config configs/bert_rte.yaml --seed 11 --lr 2e-5 --epochs 1 --tag smoke
```

Xem `train_samples_per_second` trong `runs/bert/rte/seed11_smoke/metrics.json`, ước lượng thời gian MNLI:
`3 epoch × ~373k mẫu / tốc độ`, nhân đôi cho DeBERTa và MoEBERT. Nếu quá ~4 giờ một lần chạy, mở
`configs/common.yaml` và đặt `mnli_train_subset: 100000`. Cả 4 mô hình sẽ dùng chung đúng 100k mẫu đó.

## 4. Chạy thí nghiệm

Mỗi lệnh `nli-sweep` chạy trọn một cặp (model, task): dò LR nếu config để `lr: null`, rồi chạy đủ các seed.
Run nào đã xong (có `metrics.json`) sẽ được bỏ qua, nên khi Colab ngắt giữa chừng thì chỉ cần chạy lại đúng lệnh cũ.

```bash
# Phase 1 — BERT-base (PHẢI chạy trước MoEBERT: checkpoint seed 11 là teacher)
uv run nli-sweep --config configs/bert_rte.yaml
uv run nli-sweep --config configs/bert_qnli.yaml
uv run nli-sweep --config configs/bert_mnli.yaml

# Phase 2 — DeBERTa-base
uv run nli-sweep --config configs/deberta_rte.yaml
uv run nli-sweep --config configs/deberta_qnli.yaml
uv run nli-sweep --config configs/deberta_mnli.yaml

# Phase 3 — FNet-base
uv run nli-sweep --config configs/fnet_rte.yaml
uv run nli-sweep --config configs/fnet_qnli.yaml
uv run nli-sweep --config configs/fnet_mnli.yaml

# Phase 4 — MoEBERT (cần runs/bert/<task>/seed11/model)
uv run nli-sweep --config configs/moebert_rte.yaml
uv run nli-sweep --config configs/moebert_qnli.yaml
uv run nli-sweep --config configs/moebert_mnli.yaml
```

Hoặc chạy hết một lèo: `bash scripts/run_all.sh` (hay `bash scripts/run_all.sh rte` để chỉ chạy RTE).

Chạy riêng một seed: `uv run nli-train --config configs/deberta_mnli.yaml --seed 11 --save-model`.

| Task | Seed | Lý do |
| --- | --- | --- |
| RTE | 11, 22, 33, 44, 55 | dev chỉ 277 câu, kết quả dao động mạnh |
| QNLI | 11, 22, 33 | |
| MNLI | 11 | dev ~10k câu, 1 seed đủ ổn định |

## 5. Chi phí, tổng hợp, demo

```bash
uv run nli-cost        # Phase 5 -> results/cost/<model>.json
uv run nli-analyze     # bảng + hình + phân tích lỗi -> results/
uv run nli-demo        # demo Gradio (cần uv sync --extra demo); --share để có link công khai
```

`nli-analyze` sinh ra:

| File | Nội dung |
| --- | --- |
| `results/main_table.md` | accuracy mean ± std, mỗi mô hình × task |
| `results/reproduce_table.md` | so với số công bố, kèm độ lệch và nguồn |
| `results/cost_table.md` | tham số, GFLOPs, thời gian train MNLI, thông lượng GPU, độ trễ CPU |
| `results/tradeoff.png` | accuracy MNLI-m theo chi phí suy luận, có biên Pareto |
| `results/error/slice_accuracy.csv` | accuracy theo lát cắt: phủ định, trùng từ vựng, độ dài, thể loại, nhãn |
| `results/error/heuristic_errors.csv` | tỉ lệ đoán contradiction khi có phủ định, đoán entailment khi trùng từ nhiều |
| `results/error/confusion_<model>.csv` | ma trận nhầm lẫn |
| `results/error/agreement_patterns.csv`, `pairwise_agreement.csv` | các mô hình đúng/sai giống nhau đến đâu |
| `results/error/examples_*.jsonl` | ví dụ cụ thể (cả 4 cùng sai, chỉ một mô hình sai, ...) để đọc tay |

## Mỗi thư mục run có gì

```
runs/<model>/<task>/seed<k>/
├── metrics.json              dev_acc, test_acc (MNLI: test_m_acc, test_mm_acc), thời gian, bộ nhớ, số tham số
├── predictions/<test>.jsonl  {idx, label, pred, probs} cho từng mẫu test
├── config.yaml               config đã áp dụng
├── env.txt                   GPU, CUDA, phiên bản thư viện
└── model/                    checkpoint (chỉ seed 11)
```

"Test" ở đây là **validation chính thức của GLUE**, vì GLUE giấu nhãn test thật. Dev nội bộ được tách từ train
(`configs/common.yaml`) và chỉ dùng để chọn LR. Kết quả trên test không bao giờ được dùng để chọn gì.

## Chạy trên Kaggle

Dùng notebook có sẵn `kaggle/nli-arch-benchmark-kaggle.ipynb` (*File → Import Notebook* trên Kaggle). Hướng dẫn nằm ngay ô đầu của notebook. Tóm tắt:

1. Upload `nli-arch-benchmark.zip` thành một Kaggle Dataset rồi *Add Input*, hoặc điền `GIT_URL` trong notebook.
2. Settings: GPU T4 x2 hoặc P100, Internet **On**.
3. *Save Version → Save & Run All*. Notebook chạy nền và tự dừng trước giới hạn 12 giờ
   (biến môi trường `NLI_DEADLINE` giúp `nli-sweep` không bắt đầu run nào không kịp xong).
4. Phiên sau: *Add Input* output của version trước, rồi chạy lại. Notebook tự khôi phục `runs/`, `splits/`, `results/` và làm tiếp.
5. Tải `nli_results_light.zip` (metrics, predictions, bảng; không có checkpoint) ở tab *Output* để commit lên git.

## Chạy trên Colab

- **Giữ kết quả khi phiên bị ngắt** (Colab): mount Drive và trỏ `runs/` sang Drive trước khi chạy:
  ```bash
  mkdir -p /content/drive/MyDrive/nli-runs && ln -s /content/drive/MyDrive/nli-runs runs
  ```
- **Kaggle 2×T4**: code tự giới hạn ở GPU 0 (`CUDA_VISIBLE_DEVICES=0`). Nếu dùng 2 GPU, batch hiệu dụng và thời gian đo sẽ khác các mô hình còn lại.
- **Cùng loại GPU**: mọi run trong bảng so sánh nên chạy trên cùng loại GPU. Cột `gpu` trong `metrics.json` giúp kiểm tra.
- **Hết bộ nhớ (OOM)**: tăng `grad_accum` trong config (vd. 1 → 2). Batch hiệu dụng giữ nguyên nên kết quả vẫn so được.

## Ghi chú kỹ thuật

**DeBERTa.** Dùng bản cài trên Hugging Face (`microsoft/deberta-base`, v1, đúng bản trong paper). Repo gốc
cần PyTorch 1.3 + CUDA 10, không chạy được trên Colab hiện nay. Siêu tham số chọn trong lưới Table 9 của paper.
Paper không báo QNLI/RTE cho bản base, nên hai task này không có số công bố để đối chiếu.

**FNet.** Dùng bản PyTorch trên Hugging Face (code gốc là JAX). FNet không có attention mask, token pad cũng đi vào
phép biến đổi Fourier, nên mọi câu được **pad cố định 512 token** như lúc pretrain (khuyến nghị của tài liệu HF).
cuFFT ở fp16 chỉ nhận kích thước luỹ thừa của 2, nên `modeling.patch_fnet_fft` ép riêng phép FFT chạy fp32; phần
còn lại vẫn fp16. Paper không công bố LR fine-tune, nên mọi task của FNet đều dò LR.

**MoEBERT — nhóm tự cài lại theo paper** (`modeling.py`, `train.DistillTrainer`). Repo gốc là bản sửa của
một phiên bản transformers cũ, không cài chung môi trường được. Bản cài lại bám theo paper:

| Thành phần | Theo paper | Cài trong repo |
| --- | --- | --- |
| Khởi tạo | BERT-base đã fine-tune trên task | checkpoint seed 11 của Phase 1 |
| Importance (Eq. 4) | Taylor bậc 1, cộng trị tuyệt đối qua dữ liệu | như paper, nhưng lấy trị tuyệt đối theo **batch 32** thay vì từng mẫu để chạy nhanh |
| Expert | 4 expert × 768, top-512 neuron dùng chung | như paper; phần riêng chia round-robin theo thứ hạng importance |
| Định tuyến | hash ngẫu nhiên theo id token | bảng hash ngẫu nhiên cố định mỗi lớp (`hash_seed`) |
| Loss | CE + λ·(Σ MSE hidden mỗi lớp + KL hai chiều) | như paper, λ theo Table 7 |
| Siêu tham số | Table 7, 8 GPU | quy về 1 GPU, giữ batch tổng bằng `grad_accum` |
| max_len RTE/QNLI | 512 | 256 cho công bằng với mô hình khác (xem `nli-stats`) |

Muốn tham khảo code gốc: `uv run nli-download --skip-models --skip-data --with-moebert-repo` (clone vào `third_party/MoEBERT/`).

## Nguồn code và phần nhóm tự viết

- Checkpoint và cài đặt mô hình BERT, DeBERTa, FNet: thư viện [Hugging Face Transformers](https://github.com/huggingface/transformers).
- Dữ liệu: [GLUE trên Hugging Face](https://huggingface.co/datasets/nyu-mll/glue).
- Thuật toán MoEBERT: [Zuo et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.116.pdf); repo gốc [SimiaoZuo/MoEBERT](https://github.com/SimiaoZuo/MoEBERT) chỉ dùng để tham khảo.
- Nhóm tự viết: toàn bộ `src/nli_bench/` (pipeline, cài lại MoEBERT, đo chi phí, phân tích lỗi, demo) và `configs/`.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
| --- | --- |
| `train.lr đang để trống` | config đó cần dò LR: dùng `nli-sweep` thay vì `nli-train`, hoặc truyền `--lr` |
| `Chưa có teacher runs/bert/<task>/seed11/model` | chạy `nli-sweep --config configs/bert_<task>.yaml` trước |
| `splits/<task>_dev.json được tạo cho train N mẫu...` | dataset đã đổi; chỉ xoá file đó nếu chắc chắn muốn chia lại (mọi run cũ sẽ không còn so được) |
| `CUDA out of memory` | tăng `grad_accum` trong config |
| Muốn chạy lại một run đã xong | thêm `--force` |
