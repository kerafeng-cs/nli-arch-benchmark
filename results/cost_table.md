| model | weights | params_M | params_per_token_M | GFLOPs@128 | GFLOPs@512 | train_mnli_min | train_mnli_total_min | gpu_native_samples_s | gpu_native_seq_len | gpu_fixed128_samples_s | cpu_ms | peak_mem_infer_gb | gpu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bert | fine-tuned (mnli seed11) | 109.5 | 109.5 | 22.35 | 96.64 | 81.7 | 81.7 | 642.7 | dynamic<= 128 | 525.3 | 146.4 | 0.61 | Tesla T4 |
| deberta | fine-tuned (mnli seed11) | 139.2 | 139.2 | 30.8 | 144.96 | 148.5 | 148.5 | 442.5 | dynamic<= 128 | 312.0 | 211.6 | 1.07 | Tesla T4 |
| fnet | fine-tuned (mnli seed11) | 82.9 | 82.9 | 14.75 | 59.03 | 560.0 | 560.0 | 86.4 | 512 | 339.0 | 101.2 | 1.74 | Tesla T4 |
| moebert | fine-tuned (mnli seed11) | 109.5 | 67.0 | 11.48 | 53.15 | 166.4 | 271.7 | 989.9 | dynamic<= 128 | 794.3 | 122.0 | 0.57 | Tesla T4 |
