# Phân tích lỗi fnet (seed 11), đối chiếu bert


## RTE: ma trận nhầm lẫn fnet

| gold \ pred | E | NE | Tổng hàng |
| --- | --- | --- | --- |
| E | 84 | 62 | 146 |
| NE | 61 | 70 | 131 |


## QNLI: ma trận nhầm lẫn fnet

| gold \ pred | E | NE | Tổng hàng |
| --- | --- | --- | --- |
| E | 2335 | 367 | 2702 |
| NE | 527 | 2234 | 2761 |


## MNLI-m: ma trận nhầm lẫn fnet

| gold \ pred | E | N | C | Tổng hàng |
| --- | --- | --- | --- | --- |
| E | 2750 | 498 | 231 | 3479 |
| N | 380 | 2315 | 428 | 3123 |
| C | 325 | 432 | 2456 | 3213 |


## MNLI-mm: ma trận nhầm lẫn fnet

| gold \ pred | E | N | C | Tổng hàng |
| --- | --- | --- | --- | --- |
| E | 2808 | 439 | 216 | 3463 |
| N | 438 | 2283 | 408 | 3129 |
| C | 325 | 471 | 2444 | 3240 |


## summary

| set | model | n | correct | wrong | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| RTE | fnet | 277 | 154 | 123 | 55.6 | 55.48 |
| RTE | bert | 277 | 190 | 87 | 68.59 | 68.35 |
| QNLI | fnet | 5463 | 4569 | 894 | 83.64 | 83.63 |
| QNLI | bert | 5463 | 4979 | 484 | 91.14 | 91.14 |
| MNLI-m | fnet | 9815 | 7521 | 2294 | 76.63 | 76.55 |
| MNLI-m | bert | 9815 | 8258 | 1557 | 84.14 | 84.11 |
| MNLI-mm | fnet | 9832 | 7535 | 2297 | 76.64 | 76.52 |
| MNLI-mm | bert | 9832 | 8323 | 1509 | 84.65 | 84.62 |


## directions

| set | model | direction | errors | row_total | pct |
| --- | --- | --- | --- | --- | --- |
| RTE | fnet | E → NE | 62 | 146 | 42.47 |
| RTE | fnet | NE → E | 61 | 131 | 46.56 |
| RTE | bert | E → NE | 39 | 146 | 26.71 |
| RTE | bert | NE → E | 48 | 131 | 36.64 |
| QNLI | fnet | E → NE | 367 | 2702 | 13.58 |
| QNLI | fnet | NE → E | 527 | 2761 | 19.09 |
| QNLI | bert | E → NE | 251 | 2702 | 9.29 |
| QNLI | bert | NE → E | 233 | 2761 | 8.44 |
| MNLI-m | fnet | E → N | 498 | 3479 | 14.31 |
| MNLI-m | fnet | E → C | 231 | 3479 | 6.64 |
| MNLI-m | fnet | N → E | 380 | 3123 | 12.17 |
| MNLI-m | fnet | N → C | 428 | 3123 | 13.7 |
| MNLI-m | fnet | C → E | 325 | 3213 | 10.12 |
| MNLI-m | fnet | C → N | 432 | 3213 | 13.45 |
| MNLI-m | bert | E → N | 433 | 3479 | 12.45 |
| MNLI-m | bert | E → C | 165 | 3479 | 4.74 |
| MNLI-m | bert | N → E | 208 | 3123 | 6.66 |
| MNLI-m | bert | N → C | 313 | 3123 | 10.02 |
| MNLI-m | bert | C → E | 135 | 3213 | 4.2 |
| MNLI-m | bert | C → N | 303 | 3213 | 9.43 |
| MNLI-mm | fnet | E → N | 439 | 3463 | 12.68 |
| MNLI-mm | fnet | E → C | 216 | 3463 | 6.24 |
| MNLI-mm | fnet | N → E | 438 | 3129 | 14.0 |
| MNLI-mm | fnet | N → C | 408 | 3129 | 13.04 |
| MNLI-mm | fnet | C → E | 325 | 3240 | 10.03 |
| MNLI-mm | fnet | C → N | 471 | 3240 | 14.54 |
| MNLI-mm | bert | E → N | 408 | 3463 | 11.78 |
| MNLI-mm | bert | E → C | 113 | 3463 | 3.26 |
| MNLI-mm | bert | N → E | 261 | 3129 | 8.34 |
| MNLI-mm | bert | N → C | 272 | 3129 | 8.69 |
| MNLI-mm | bert | C → E | 134 | 3240 | 4.14 |
| MNLI-mm | bert | C → N | 321 | 3240 | 9.91 |


## agreement

| set | both_right | only_bert_right | only_fnet_right | both_wrong | same_pred_pct |
| --- | --- | --- | --- | --- | --- |
| RTE | 126 | 64 | 28 | 59 | 66.79 |
| QNLI | 4366 | 613 | 203 | 281 | 85.06 |
| MNLI-m | 6996 | 1262 | 525 | 1032 | 79.96 |
| MNLI-mm | 7013 | 1310 | 522 | 987 | 79.62 |


## heuristics

| set | model | check | condition | hits | n | pct |
| --- | --- | --- | --- | --- | --- | --- |
| MNLI-m | fnet | nhãn thật khác C nhưng đoán C | có phủ định | 162 | 937 | 17.29 |
| MNLI-m | fnet | nhãn thật khác C nhưng đoán C | không phủ định | 497 | 5665 | 8.77 |
| MNLI-m | fnet | nhãn thật khác E nhưng đoán E | trùng từ ≥ 0,8 | 71 | 296 | 23.99 |
| MNLI-m | fnet | nhãn thật khác E nhưng đoán E | trùng từ < 0,8 | 634 | 6040 | 10.5 |
| MNLI-m | bert | nhãn thật khác C nhưng đoán C | có phủ định | 105 | 937 | 11.21 |
| MNLI-m | bert | nhãn thật khác C nhưng đoán C | không phủ định | 373 | 5665 | 6.58 |
| MNLI-m | bert | nhãn thật khác E nhưng đoán E | trùng từ ≥ 0,8 | 35 | 296 | 11.82 |
| MNLI-m | bert | nhãn thật khác E nhưng đoán E | trùng từ < 0,8 | 308 | 6040 | 5.1 |
| MNLI-mm | fnet | nhãn thật khác C nhưng đoán C | có phủ định | 135 | 796 | 16.96 |
| MNLI-mm | fnet | nhãn thật khác C nhưng đoán C | không phủ định | 489 | 5796 | 8.44 |
| MNLI-mm | fnet | nhãn thật khác E nhưng đoán E | trùng từ ≥ 0,8 | 71 | 297 | 23.91 |
| MNLI-mm | fnet | nhãn thật khác E nhưng đoán E | trùng từ < 0,8 | 692 | 6072 | 11.4 |
| MNLI-mm | bert | nhãn thật khác C nhưng đoán C | có phủ định | 86 | 796 | 10.8 |
| MNLI-mm | bert | nhãn thật khác C nhưng đoán C | không phủ định | 299 | 5796 | 5.16 |
| MNLI-mm | bert | nhãn thật khác E nhưng đoán E | trùng từ ≥ 0,8 | 41 | 297 | 13.8 |
| MNLI-mm | bert | nhãn thật khác E nhưng đoán E | trùng từ < 0,8 | 354 | 6072 | 5.83 |


## per_class

| set | model | class | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| RTE | fnet | E | 57.93 | 57.53 | 57.73 |
| RTE | fnet | NE | 53.03 | 53.44 | 53.23 |
| RTE | bert | E | 69.03 | 73.29 | 71.1 |
| RTE | bert | NE | 68.03 | 63.36 | 65.61 |
| QNLI | fnet | E | 81.59 | 86.42 | 83.93 |
| QNLI | fnet | NE | 85.89 | 80.91 | 83.33 |
| QNLI | bert | E | 91.32 | 90.71 | 91.01 |
| QNLI | bert | NE | 90.97 | 91.56 | 91.26 |
| MNLI-m | fnet | E | 79.59 | 79.05 | 79.32 |
| MNLI-m | fnet | N | 71.34 | 74.13 | 72.71 |
| MNLI-m | fnet | C | 78.84 | 76.44 | 77.62 |
| MNLI-m | bert | E | 89.36 | 82.81 | 85.96 |
| MNLI-m | bert | N | 77.95 | 83.32 | 80.54 |
| MNLI-m | bert | C | 85.31 | 86.37 | 85.83 |
| MNLI-mm | fnet | E | 78.63 | 81.09 | 79.84 |
| MNLI-mm | fnet | N | 71.5 | 72.96 | 72.22 |
| MNLI-mm | fnet | C | 79.66 | 75.43 | 77.49 |
| MNLI-mm | bert | E | 88.16 | 84.96 | 86.53 |
| MNLI-mm | bert | N | 78.08 | 82.97 | 80.45 |
| MNLI-mm | bert | C | 87.85 | 85.96 | 86.9 |


## train_cost

| model | task | n_seeds | n_params | train_runtime_s_mean | train_runtime_s_std | peak_vram_gib_mean | train_samples_per_s_mean | max_len | batch_size | epochs | n_train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fnet | rte | 5 | 82862594 | 324.4 | 0.31 | 6.64 | 34.54 | 512 | 16 | 5.0 | 2241 |
| fnet | qnli | 3 | 82862594 | 8891.31 | 354.97 | 6.93 | 33.61 | 512 | 32 | 3.0 | 99506 |
| fnet | mnli | 1 | 82863363 | 33601.75 |  | 6.93 | 33.31 | 512 | 32 | 3.0 | 373067 |
| bert | rte | 5 | 109483778 | 95.69 | 0.27 | 3.01 | 117.1 | 256 | 16 | 5.0 | 2241 |
| bert | qnli | 3 | 109483778 | 1442.89 | 2.39 | 4.58 | 206.89 | 256 | 32 | 3.0 | 99506 |
| bert | mnli | 1 | 109484547 | 4899.59 |  | 3.0 | 228.43 | 128 | 32 | 3.0 | 373067 |


## Nhóm lỗi

1. Ý nghĩa từ và diễn đạt
2. Vai trò và quan hệ
3. Logic và phạm vi
4. Chi tiết không có căn cứ trong tiền đề
5. Suy luận gián tiếp hoặc kiến thức thường thức

Điền cột `group` (1–5) trong samples_*.csv.
