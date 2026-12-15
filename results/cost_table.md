| model | weights | params_M | params_per_token_M | GFLOPs@128 | GFLOPs@512 | train_mnli_min | train_mnli_total_min | gpu_native_samples_s | gpu_native_seq_len | gpu_fixed128_samples_s | cpu_ms | peak_mem_infer_gb | gpu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bert | fine-tuned (mnli seed11) | 109.5 | 109.5 | 22.35 | 96.64 | 81.7 | 81.7 | 609.5 | dynamic<= 128 | 500.6 | 144.3 | 0.61 | Tesla T4 |
| fnet | fine-tuned (mnli seed11) | 82.9 | 82.9 | 14.75 | 59.03 | 560.0 | 560.0 | 86.4 | 512 | 339.0 | 101.2 | 1.74 | Tesla T4 |
