# Phân tích toán học WhitenedCSE — Project CS115

Project môn **Toán cho Khoa học Máy tính (CS115)**, Trường ĐH Công nghệ Thông tin, ĐHQG-HCM.

Mục tiêu:
- phân tích toàn bộ các thành phần toán học trong pipeline của bài báo *WhitenedCSE: Whitening-based Contrastive Learning of Sentence Embeddings* (Zhuo và cs., ACL 2023);
- đối chiếu paper với code công bố;
- kiểm chứng bằng thí nghiệm và mở rộng bằng các biến thể mới.

- Bài báo: [`docs/paper/WhitenedCSE_ACL2023.pdf`](docs/paper/WhitenedCSE_ACL2023.pdf)
- Code gốc của tác giả: https://github.com/SupstarZh/WhitenedCSE (commit `65fe70a`)
- Kế hoạch chi tiết: [`docs/ke_hoach.md`](docs/ke_hoach.md)

## Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt            # thư viện cho các thí nghiệm chạy CPU
├── docs/
│   ├── ke_hoach.md             # kế hoạch: bản đồ thành phần toán, lỗi paper, đối chiếu code, thí nghiệm
│   └── paper/                  # bài báo gốc
├── experiments/                # mỗi giai đoạn thí nghiệm một thư mục, có KET_QUA.md riêng
│   ├── A_mo_phong_so/          # giai đoạn A: thí nghiệm số trên dữ liệu Gauss tổng hợp (CPU)
│   │   ├── run.py
│   │   ├── KET_QUA.md
│   │   ├── ket_qua.json
│   │   └── figures/
│   ├── B_mo_hinh_co_san/       # giai đoạn B: chấm mô hình có sẵn (job Kaggle) + phân tích hình học (analyze.py)
│   ├── results.csv             # bảng kết quả các run GPU
│   └── runs/                   # run card từng run
├── src/wcse_eval/              # code đánh giá: encoder, SentEval, MTEB, xuất embedding
├── jobs/, kaggle_job.sh        # job GPU chạy trên notebook Kaggle nnnho2605/whitenedcse-cs115
├── tests/                      # test CPU (BERT ngẫu nhiên siêu nhỏ + dữ liệu giả)
└── report/                     # báo cáo cuối kỳ và slide
```

## Tiến độ

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| A | Thí nghiệm số: PCA/ZCA, làm trắng theo nhóm, hoán vị, các dạng loss, gradient qua phân rã trị riêng | Xong — [kết quả](experiments/A_mo_phong_so/KET_QUA.md) |
| B | Chấm 6 biến thể mô hình có sẵn (STS, chuyển giao, MTEB nhỏ) và phân tích hình học | Xong — [kết quả](experiments/B_mo_hinh_co_san/KET_QUA.md) |
| C | Tự cài lại, huấn luyện 3 seed, ablation | Chưa làm |
| D | Sáng tạo: làm trắng Newton–Schulz, phép quay trực giao ngẫu nhiên | Chưa làm |

## Chạy lại giai đoạn A

```bash
pip install -r requirements.txt
python experiments/A_mo_phong_so/run.py
```
