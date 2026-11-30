# Giai đoạn B — Chấm lại các mô hình có sẵn và phân tích hình học embedding

**Chạy:** 30/11/2026.
- Kaggle 2×T4, các bản v8 (main), v9 (hoaithu), v10 (khanghunter) của notebook `nnnho2605/whitenedcse-cs115`, commit `50b9d98`.
- SentEval bản sửa của SimCSE (commit `102d450`), mode test. MTEB `2.27.14`.
- Artifact nằm ở release [`b-eval`](https://github.com/NgocNhoNguyen2605n/WhitenedCSE-CS115/releases/tag/b-eval): 6 file tar, mỗi file gồm kết quả, embedding, meta và log.
- Phân tích hình học: `python experiments/B_mo_hinh_co_san/analyze.py outputs/b_eval` (CPU, khoảng 45 giây) → `ket_qua_b.json`, `figures/B_pho_tri_rieng.png`.

**Sáu biến thể:**

| Mã | Mô hình | Cách lấy vector câu |
|---|---|---|
| `bert_cls` | bert-base-uncased | [CLS] |
| `bert_avgfl` | bert-base-uncased | trung bình lớp 1 và lớp cuối |
| `bert_whiten` | bert-base-uncased | như trên, rồi làm trắng (μ, W ước lượng trên 20 000 câu wiki) |
| `simcse` | princeton-nlp/unsup-simcse-bert-base-uncased | [CLS] trước pooler |
| `wcse_cbp` | SupstarZh/whitenedcse-bert-base (revision `00fc045`) | [CLS] trước pooler |
| `wcse_cls` | như trên | qua pooler; pooler lấy từ `mlp.dense` đã huấn luyện |

Mỗi biến thể chấm một lần. Chỉ phần chuyển giao có tính ngẫu nhiên (seed 1111).

---

## 1. Tái lập số trong paper (STS, Spearman ×100)

| Biến thể | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | **TB** | Paper | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| `simcse` | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | **76.25** | 76.25 | **0.00** |
| `wcse_cbp` | 70.92 | 84.43 | 76.84 | 83.82 | 80.17 | 80.65 | 72.75 | **78.51** | 78.78 | −0.27 |
| `wcse_cls` | 70.53 | 83.99 | 76.70 | 83.15 | 80.11 | 80.42 | 72.66 | **78.22** | 78.78 | −0.56 |
| `bert_avgfl` | 45.09 | 64.30 | 54.56 | 70.52 | 67.87 | 59.05 | 63.75 | **60.73** | 56.70 | +4.03 |
| `bert_whiten` | 46.71 | 64.72 | 57.08 | 70.89 | 68.31 | 61.17 | 63.38 | **61.75** | 66.28 | −4.53 |
| `bert_cls` | 21.53 | 32.11 | 21.28 | 37.89 | 44.24 | 20.29 | 42.42 | **31.39** | — | — |

Trả lời theo từng mô hình:
- **SimCSE tái lập khớp tuyệt đối trên cả 7 bộ**, nên quy trình chấm của ta đúng.
- **Checkpoint WhitenedCSE công bố không tái tạo được số trong paper:**
  - trung bình thấp hơn 0.27;
  - từng bộ lệch nhiều hơn thế: STS12 70.92 so với 74.03 (−3.11), STS-B 80.65 so với 81.14, SICK-R 72.75 so với 71.33 (+1.42).
  
  Vậy checkpoint công bố không phải mô hình đã cho ra Bảng 1.
- Hai mốc BERT lệch so với paper vì định nghĩa khác nhau:
  - `bert_avgfl` lấy lớp 1 + lớp cuối; theo hiểu biết của tôi (chưa kiểm), số 56.70 dùng lớp embedding thay cho lớp 1.
  - `bert_whiten` ước lượng làm trắng trên câu wiki; Su và cs. 2021 ước lượng ngay trên câu của các bộ STS.

## 2. Tác vụ chuyển giao (độ chính xác, hồi quy logistic, 10-fold)

| Biến thể | MR | CR | SUBJ | MPQA | SST2 | TREC | MRPC | **TB** | Paper | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| `simcse` | 81.18 | 86.46 | 94.43 | 88.87 | 85.50 | 89.80 | 74.49 | **85.82** | 85.81 | +0.01 |
| `wcse_cbp` | 80.91 | 86.36 | 94.96 | 89.38 | 85.78 | 89.20 | 74.90 | **85.93** | 86.40 | −0.47 |
| `wcse_cls` | 80.66 | 85.25 | 94.07 | 88.68 | 84.90 | 87.80 | 75.01 | **85.20** | 86.40 | −1.20 |
| `bert_cls` | 81.83 | 87.39 | 95.48 | 88.21 | 86.49 | 91.00 | 72.29 | **86.10** | 84.66 | +1.44 |
| `bert_avgfl` | 80.98 | 86.57 | 95.19 | 89.41 | 84.95 | 90.40 | 73.74 | **85.89** | — | — |
| `bert_whiten` | 80.60 | 86.70 | 94.59 | 88.38 | 83.96 | 90.20 | 67.77 | **84.60** | — | — |

Kết luận:
- WhitenedCSE hơn SimCSE chỉ 0.11 điểm trung bình (85.93 so với 85.82), nằm trong mức dao động của phép kiểm tra chéo 10-fold.
- BERT gốc ([CLS]) còn cao hơn cả hai. Tác vụ chuyển giao gần như không phân biệt được các phương pháp.

## 3. MTEB nhỏ (main score ×100, split test) — phép thử ngoài STS

| Biến thể | STSBenchmark | Banking77 | 20News (phân cụm) | SciFact (truy hồi) | AskUbuntu (xếp hạng) | Sprint (cặp câu) | **TB** | Δ so với SimCSE |
|---|---|---|---|---|---|---|---|---|
| `simcse` | 76.84 | 74.43 | 26.39 | 28.13 | 51.88 | 79.35 | **56.17** | 0 |
| `wcse_cbp` | 80.64 | 75.59 | 25.31 | 36.24 | 51.60 | 87.48 | **59.48** | +3.31 |
| `wcse_cls` | 80.41 | 74.40 | 23.43 | 34.35 | 50.75 | 86.74 | **58.35** | +2.18 |
| `bert_whiten` | 61.17 | 71.24 | 17.29 | 36.80 | 49.50 | 73.47 | **51.58** | −4.59 |
| `bert_avgfl` | 59.04 | 70.75 | 24.67 | 19.32 | 48.64 | 63.69 | **47.68** | −8.49 |
| `bert_cls` | 20.30 | 50.80 | 16.16 | 0.89 | 41.38 | 3.65 | **22.20** | −33.97 |

Kết luận:
- Trên MTEB, WhitenedCSE hơn SimCSE rõ hơn so với trên STS, chủ yếu nhờ truy hồi (SciFact +8.1) và nhận diện câu trùng (Sprint +8.1).
- Riêng phân cụm 20News thì WhitenedCSE kém hơn (−1.1).
- Lưu ý: SciFact cao nhất lại là BERT làm trắng hậu kỳ (36.80).

## 4. Hình học embedding: khớp, đều, dị hướng

Đo trên STS-B dev (cùng tập câu với Hình 3 của paper): ℓ_align trên 264 cặp có điểm ≥ 4, ℓ_uniform và cosine trung bình trên 3 000 câu. Cột "hạng hiệu dụng" và "λ₁/Σλ" đo trên 20 000 câu wiki. Đo trên wiki cho cùng thứ tự xếp hạng.

| Biến thể | ℓ_align ↓ | ℓ_uniform ↓ | cosine TB | hạng hiệu dụng | λ₁ / Σλ |
|---|---|---|---|---|---|
| `bert_cls` | 0.174 | −1.05 | 0.720 | 150 | 0.133 |
| `bert_avgfl` | 0.157 | −1.46 | 0.624 | 260 | 0.048 |
| `bert_whiten` | 0.540 | **−3.65** | 0.052 | 768 | 0.001 |
| `simcse` | 0.215 | −2.66 | 0.314 | 250 | 0.022 |
| `wcse_cbp` | **0.124** | −1.53 | 0.610 | 188 | 0.021 |
| `wcse_cls` | 0.136 | −1.66 | 0.576 | 159 | 0.023 |

Kết luận:
- **Checkpoint WhitenedCSE khớp tốt hơn SimCSE (0.124 so với 0.215), nhưng kém đều hơn nhiều (−1.53 so với −2.66).**
  - Cosine trung bình giữa hai câu bất kỳ là 0.61, gần bằng BERT gốc (0.72). Nghĩa là embedding vẫn nằm trong một "nón hẹp".
  - Điều này **ngược với Hình 3 và luận điểm "đều hơn" của paper**.
  - Giải thích hợp lý: lúc kiểm tra, code bỏ SGW (`--mlp_only_train`), nên độ đều mà SGW tạo ra trong lúc huấn luyện không còn trong biểu diễn dùng để chấm. Paper có thể đã đo trên đặc trưng *sau* SGW.
- BERT làm trắng hậu kỳ là ví dụ ngược lại: đều nhất nhưng khớp tệ nhất (0.54).
- Như vậy chất lượng STS không tăng đơn điệu theo độ đều. Cái quyết định là cân bằng giữa khớp và đều, đúng như Wang & Isola (2020) mô tả.

## 5. Hoán vị có giúp khử tương quan trên embedding BERT thật không? (nối với A3)

**Cấu trúc tương quan giữa các kênh** (trung bình |corr|; ma trận hiệp phương sai ước lượng trên 20 000 câu wiki):

| Biến thể | kênh kề nhau (i, i+1) | mọi cặp | trong khối g = 6 | 6 kênh ngẫu nhiên |
|---|---|---|---|---|
| [CLS] của BERT gốc | 0.113 | 0.110 | 0.112 | 0.111 |
| `simcse` | 0.056 | 0.059 | 0.058 | 0.059 |
| `wcse_cbp` | 0.065 | 0.066 | 0.065 | 0.065 |

**Sai số làm trắng theo khối ‖WᵀΣW − I‖_F/√d**, dùng Σ thật, so sánh có và không hoán vị (trung bình 5 hoán vị):

| Đặc trưng | không làm trắng | g = 2, không hoán vị | g = 2, có hoán vị | g = 6, không hoán vị | g = 6, có hoán vị | g = 96 | g = 768 |
|---|---|---|---|---|---|---|---|
| [CLS] của BERT gốc (đầu vào SGW lúc bắt đầu huấn luyện) | 4.48 | 3.67 | 3.70 | 3.08 | 3.10 | 1.36 | 0.04 |
| `wcse_cbp` (đầu vào SGW lúc cuối huấn luyện) | 2.30 | 2.28 | 2.27 | 2.25 | 2.25 | 1.66 | 0.04 |

Kết luận:
- **Embedding BERT thật không có cấu trúc "kênh kề nhau tương quan mạnh hơn"**: |corr| của cặp kề nhau bằng mức trung bình mọi cặp, và trong một khối thì bằng ngẫu nhiên. Vì vậy hoán vị không cải thiện chút nào khả năng khử tương quan: sai số có và không hoán vị trùng nhau tới 0.03. Lý do "hoán vị giúp khử tương quan tốt hơn" ở Mục 3.2.2 của paper không có cơ sở trên dữ liệu thật. Kết quả này khớp với dự đoán từ giai đoạn A.
- Với nhóm 2 chiều (như paper) và 6 chiều (như code), làm trắng gần như **không làm trắng gì** trên đặc trưng cuối huấn luyện: sai số chỉ giảm từ 2.30 xuống 2.28 và 2.25. Phải tới g = 96 mới thấy tác dụng rõ.

## 6. Phát hiện về checkpoint công bố (đọc trực tiếp các file của checkpoint)

- Checkpoint là thư mục output thô của trainer SimCSE: kiến trúc `BertForCL`, thư mục `best_model_checkpoint` mang tên `result/my-unsup-simcse-bert-base-uncased`.
- **Batch hiệu dụng 256** (3 907 bước trên 1 triệu câu), trong khi paper ghi 64. Checkpoint tốt nhất ở bước 3 375, STS-B dev 80.65.
- `config.json` có các tham số `hidden_dropout_prob_noise`, `hidden_dropout_prob_noise2`, `attention_probs_dropout_prob_noise` mà paper không nhắc tới. Có thể đã dùng thêm một cơ chế nhiễu dropout chưa được mô tả.
- **State dict không có bộ đệm nào của SGW**: không có `mlp.dbn.running_mean` hay `running_covariance`, dù module SGW trong code có đăng ký hai bộ đệm này. Ngoài encoder, checkpoint chỉ còn `mlp.dense.*`. Do đó **không xác nhận được checkpoint này được huấn luyện với SGW**. Đây là một lý do nữa để tự huấn luyện lại ở giai đoạn C.

## Giới hạn

- Mỗi biến thể chỉ chấm một lần. SentEval và MTEB tất định với một mô hình cố định, trừ phần chuyển giao (seed 1111).
- Hình học được đo trên biểu diễn dùng lúc kiểm tra, không phải trên đặc trưng sau SGW lúc huấn luyện (checkpoint không chứa SGW).
- `bert_whiten` khác cấu hình của Su và cs. 2021 (tập câu dùng để ước lượng), nên không so trực tiếp được với số 66.28.
- Chi phí: phần chuyển giao của SentEval (10-fold, PyTorch) chiếm khoảng 2,4 giờ trên mỗi biến thể, phần lớn thời gian của job.
