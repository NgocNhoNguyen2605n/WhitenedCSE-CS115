# Phân tích toán học WhitenedCSE — Đồ án CS115

Đồ án môn **Toán cho Khoa học Máy tính (CS115)**, Trường ĐH Công nghệ Thông tin, ĐHQG-HCM.

Mục tiêu:
- phân tích các thành phần toán học trong bài báo *WhitenedCSE: Whitening-based Contrastive Learning of Sentence Embeddings* (Zhuo và cs., ACL 2023);
- đối chiếu lý thuyết trong bài báo với mã nguồn công bố;
- tự cài lại, huấn luyện và kiểm chứng các biến thể làm trắng (PCA, ZCA, Group-whitening, SGW) cùng phần mở rộng Newton–Schulz.

- Bài báo gốc: [`docs/paper/WhitenedCSE_ACL2023.pdf`](docs/paper/WhitenedCSE_ACL2023.pdf)
- Mã gốc của tác giả: https://github.com/SupstarZh/WhitenedCSE (commit `65fe70a`)
- Tài liệu phân tích toán: [`docs/ke_hoach.md`](docs/ke_hoach.md)

## Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt                # thư viện chạy thực nghiệm CPU & vẽ hình
├── requirements-gpu.txt            # thư viện huấn luyện & đánh giá GPU
├── src/
│   ├── wcse_train/                 # tự cài lại SGW, làm trắng PCA/ZCA/Group, InfoNCE nhiều mẫu dương
│   └── wcse_eval/                  # chấm SentEval (7 bộ STS), MTEB, BERT-whitening, xuất embedding
├── experiments/
│   ├── A_mo_phong_so/              # Giai đoạn A: mô phỏng số trên CPU (PCA/ZCA, nhóm, gradient, InfoNCE)
│   ├── B_mo_hinh_co_san/           # Giai đoạn B: chấm mô hình có sẵn, phân tích dị hướng & hình học
│   ├── C_huan_luyen_lai/           # Giai đoạn C: tự huấn luyện trên Wiki-1M và đối chứng làm trắng
│   ├── D_mo_rong/                  # Giai đoạn D: kiểm chứng lặp Newton–Schulz thay thế phân rã trị riêng
│   └── results.csv                 # bảng tổng hợp kết quả GPU (Giai đoạn B và C)
├── jobs/, kaggle_job.sh            # kịch bản chạy thực nghiệm trên Kaggle 2×T4 và Modal L4
├── scripts/kaggle/release_io.py    # công cụ lưu/tải kết quả từ GitHub Release
├── slides/                         # mã nguồn LaTeX Beamer (37 trang), hình vẽ và kịch bản vẽ minh họa
├── tests/                          # kiểm thử tự động trên CPU (mô hình BERT nhỏ ngẫu nhiên)
└── docs/                           # bài báo gốc và tài liệu phân tích toán học
```

## Tóm tắt kết quả thực nghiệm

| Giai đoạn | Nội dung | Kết quả |
|---|---|---|
| A | Mô phỏng số CPU: PCA/ZCA, làm trắng nhóm, hoán vị, gradient qua `eigh`, cận InfoNCE | [`experiments/A_mo_phong_so/KET_QUA.md`](experiments/A_mo_phong_so/KET_QUA.md) |
| B | Chấm 6 mô hình có sẵn (7 STS, 7 chuyển giao, MTEB) và đo dị hướng theo 12 tầng BERT | [`experiments/B_mo_hinh_co_san/KET_QUA.md`](experiments/B_mo_hinh_co_san/KET_QUA.md) |
| C | Tự huấn luyện trên `Wiki-1M` (`BERT-base`, 1 epoch, `N = 64`, `lr = 3e-5`, `seed = 1`) | [`experiments/C_huan_luyen_lai/KET_QUA.md`](experiments/C_huan_luyen_lai/KET_QUA.md) |
| D | Kiểm chứng lặp Newton–Schulz cho căn nghịch đảo ma trận hiệp phương sai | [`experiments/D_mo_rong/ns_check.json`](experiments/D_mo_rong/ns_check.json) |

### Kết quả tự huấn luyện chính trên 7 bộ STS (Spearman $\rho \times 100$)

| Phương pháp (`Wiki-1M`, `N = 64`, 1 epoch, `seed = 1`) | `STS12` | `STS13` | `STS14` | `STS15` | `STS16` | `STS-B` | `SICK-R` | **STS TB** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BERT [CLS]` (chưa huấn luyện lại) | 21,53 | 32,11 | 21,28 | 37,89 | 44,24 | 20,29 | 42,42 | **31,39** |
| `BERT-whitening` (làm trắng PCA trên 20k câu Wiki) | 46,71 | 64,72 | 57,08 | 70,89 | 68,31 | 61,17 | 63,38 | **61,75** |
| `PCA-whitening` (trong huấn luyện) | — | — | — | — | — | — | — | **NaN bước 64** |
| `ZCA-whitening` (toàn phần, `k = 1`) | 69,70 | 76,45 | 69,69 | 78,08 | 76,54 | 74,18 | 69,66 | **73,47** |
| `SimCSE` (không làm trắng) | 70,66 | 80,39 | 73,09 | 81,75 | 76,95 | 77,06 | 69,08 | **75,57** |
| `Group-whitening` (`k = 128`, `m = 1`) | 68,90 | 80,88 | 72,78 | 81,69 | 78,66 | 78,22 | 70,55 | **75,95** |
| **`WhitenedCSE` (`SGW`, `k = 128`, `m = 3` + Dropout)** | **71,01** | **83,35** | **75,49** | **81,97** | **78,65** | **79,62** | **70,60** | **77,24** |

## Hướng dẫn chạy lại

### 1. Chạy mô phỏng số và kiểm thử trên CPU

```bash
pip install -r requirements.txt
python experiments/A_mo_phong_so/run.py
python experiments/D_mo_rong/ns_check.py
python tests/test_wcse_train.py
```

### 2. Vẽ lại các hình minh họa và demo cặp câu

Các tệp embedding mẫu đã xuất sẵn nằm trong GitHub Release [`b-eval`](https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/releases/tag/b-eval). Sau khi tải và giải nén vào `outputs/b_eval/`:

```bash
python slides/figures/ve_so_sanh_3_huong.py --download
python slides/figures/ve_pca_vs_zca_on_dinh.py
python slides/figures/ve_sgw_pipeline.py
python slides/figures/ve_thuc_nghiem_stsb.py
python slides/figures/ve_demo_cap_cau.py
```

### 3. Huấn luyện trên GPU

```bash
# Chạy 6 cấu hình đối chứng trên Kaggle 2×T4
JOB=c_table36 bash kaggle_job.sh

# Hoặc chạy đối chứng SGW vs Group-whitening (m = 3 + Dropout) trên Modal L4
modal run --detach jobs/modal_sgw_m3.py --session b64
```
