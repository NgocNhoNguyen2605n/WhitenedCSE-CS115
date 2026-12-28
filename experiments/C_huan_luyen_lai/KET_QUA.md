# Giai đoạn C — Tự cài lại và huấn luyện trên Wiki-1M

Mã huấn luyện tự viết nằm ở [`src/wcse_train/`](../../src/wcse_train/), dùng `bert-base-uncased`, 1 000 000 câu Wikipedia không nhãn (`Wiki-1M`), 1 epoch, chọn mốc tốt nhất trên `STS-B dev` mỗi 125 bước, chấm trên 7 bộ STS (SentEval bản sửa của SimCSE, độ đo Spearman $\rho \times 100$).

- **Đợt 1 — So sánh các phương pháp làm trắng (`v14_ket_qua.json`):** chạy trên Kaggle 2×T4 (`batch = 64`, `lr = 3e-5`, `seed = 1`).
- **Đợt 2 — Đối chứng `SGW` và `Group-whitening` với `m = 3` mẫu dương + Dropout (`modal_m3_ket_qua.json`):** chạy trên NVIDIA L4 (`jobs/modal_sgw_m3.py`, `seed = 1`).

## 1. So sánh các phương pháp làm trắng (`batch = 64`, `lr = 3e-5`, `seed = 1`)

| Cấu hình | Mã chạy | `STS12` | `STS13` | `STS14` | `STS15` | `STS16` | `STS-B` | `SICK-R` | **STS TB** | Sai số làm trắng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Không làm trắng (`SimCSE`) | `simcse_s1` | 70,66 | 80,39 | 73,09 | 81,75 | 76,95 | 77,06 | 69,08 | **75,57** | — |
| `PCA-whitening` (`g = 768`) | `pca_s1` | — | — | — | — | — | — | — | **NaN bước 64** | — |
| `ZCA-whitening` (`g = 768`) | `zca_s1` | 69,70 | 76,45 | 69,69 | 78,08 | 76,54 | 74,18 | 69,66 | **73,47** | 26,55 |
| `Group-whitening` (`k = 128`, `m = 1`) | `group_s1` | 68,90 | 80,88 | 72,78 | 81,69 | 78,66 | 78,22 | 70,55 | **75,95** | 0,00033 |
| `SGW` (`k = 128`, `m = 1`) | `sgw_m1_s1` | 67,98 | 80,97 | 73,12 | 80,32 | 78,06 | 77,70 | 71,40 | **75,65** | 0,00040 |
| `SGW` 1 lượt BERT không lặp Dropout (`m = 3`) | `wcse_s1` | 35,49 | 55,28 | 48,00 | 56,66 | 62,41 | 53,02 | 54,77 | **52,23** | 0,00117 |
| `Group-whitening` (`k = 128`, `m = 3` + Dropout) | `group_m3_b64_s1` | 70,82 | 82,51 | 75,74 | 81,18 | 79,23 | 79,58 | 71,40 | **77,21** | 0,00036 |
| **`SGW` (`k = 128`, `m = 3` + Dropout)** | **`sgw_m3_b64_s1`** | **71,01** | **83,35** | **75,49** | **81,97** | **78,65** | **79,62** | **70,60** | **77,24** | 0,00040 |

## 2. Đối chứng thêm ở `batch = 128`, `lr = 1e-5` (`m = 3` + Dropout, `seed = 1`)

| Cấu hình | Mã chạy | `STS-B dev` | `STS12` | `STS13` | `STS14` | `STS15` | `STS16` | `STS-B` | `SICK-R` | **STS TB** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SGW` (`k = 128`, `m = 3` + Dropout) | `sgw_m3_b128_s1` | 82,26 | 66,24 | 81,20 | 73,75 | 81,62 | 78,89 | 77,61 | 71,81 | **75,87** |
| `Group-whitening` (`k = 128`, `m = 3` + Dropout) | `group_m3_b128_s1` | 83,35 | 69,64 | 81,32 | 75,34 | 82,47 | 79,92 | 79,04 | 72,17 | **77,13** |

## Nhận xét chính

- Với `batch = 64 < d = 768`, làm trắng toàn phần thiếu hạng ($\operatorname{rank}(\Sigma) \le 63$): `PCA-whitening` phân kỳ (`NaN` ở bước 64) do xoay/lật trục giữa các batch, còn `ZCA-whitening` có sai số làm trắng `26,55` và tụt xuống `73,47`.
- Chia nhóm (`k = 128`, `g = 6 \le 63`) đưa sai số làm trắng về `~0,0004` và vượt `SimCSE` (`75,57`).
- Khi kết hợp chia nhóm có hoán vị với `m = 3` mẫu dương qua Dropout độc lập (`sgw_m3_b64_s1`), `WhitenedCSE` tự huấn luyện đạt cao nhất **`77,24`**, vượt `SimCSE` tự huấn luyện (`75,57`) trên cả 7/7 bộ STS.
