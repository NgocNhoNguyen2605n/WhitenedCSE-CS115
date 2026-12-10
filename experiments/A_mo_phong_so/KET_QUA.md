# Giai đoạn A — Thí nghiệm số cho các thành phần toán của WhitenedCSE

**Chạy lại:** `pip install -r requirements.txt && python experiments/A_mo_phong_so/run.py` (từ thư mục gốc). Chạy khoảng 15 giây trên CPU, seed 2023. Số liệu đầy đủ nằm trong `ket_qua.json`, hình trong `figures/`.

**Dữ liệu:** không dùng mô hình ngôn ngữ nào. Ta lấy mẫu Gauss tổng hợp x = μ + QΛ^{1/2}ξ với d = 768 (bằng BERT-base). Phổ trị riêng λ_i ∝ i^{-1.2}, phương sai trung bình bằng 1. Ta chọn ‖μ‖² = 1.5·tr(Σ) để cosine trung bình giữa hai câu bất kỳ ≈ 0.6, mô phỏng "nón hẹp" của BERT. Khi tính làm trắng, ta cộng ε = 1e-5 vào trị riêng (code gốc không có ε).

**Kiểm tra bất biến (đạt):** sau SGW, mỗi nhóm có Cov = I. Hoán vị ngược Pᵀ khôi phục đúng thứ tự kênh. Hai công thức gradient ở A6 khớp sai phân hữu hạn tới 7·10⁻⁹. Riêng A1 đối chiếu thêm với lý thuyết: tr Cov(x, h_ZCA) đo được là 450.6, lý thuyết Σ√λᵢ = 452.2.

---

## A0. Làm trắng nhóm cải thiện độ đều tới đâu? (T1, T5, T7)

Mỗi dòng là trung bình 10 batch, mỗi batch N = 128. Các biến thể SGW được làm trắng ngay trong batch, đúng như lúc huấn luyện.

| Biến thể | cosine trung bình | ℓ_uniform (càng âm càng đều) | Δ ℓ_uniform so với "trừ trung bình" | hạng hiệu dụng |
|---|---|---|---|---|
| thô | 0.609 | −1.47 | +2.13 | 33.9 |
| trừ trung bình | −0.008 | −3.60 | 0 | 33.9 |
| SGW g = 2 (384 nhóm, như paper) | −0.008 | −3.74 | −0.14 | 44.6 |
| SGW g = 6 (128 nhóm, như code) | −0.008 | −3.85 | −0.25 | 57.3 |
| SGW g = 24 | −0.008 | −3.97 | −0.37 | 87.7 |
| SGW g = 96 | −0.008 | −4.03 | −0.43 | 122.7 |
| SGW g = 768 (làm trắng toàn phần) | −0.008 | −4.03 | −0.43 | 127.0 (= N − 1) |
| ZCA toàn phần với Σ thật | 0.000 | −3.99 | −0.39 | 116.9 |

Kết luận:
- Phần lớn mức cải thiện độ đều đến từ việc **trừ trung bình** (−1.47 → −3.60). Cosine trung bình sau bước này đúng bằng −1/(N−1) = −0.0079.
- Phần làm trắng chỉ thêm khoảng −0.1 đến −0.4. Nhóm càng lớn thì hạng hiệu dụng càng cao, nhưng không thể vượt N − 1.

## A1. PCA hay ZCA? (T6)

**Câu hỏi 1: phép làm trắng nào giữ dữ liệu gần bản gốc nhất?** Ước lượng Σ từ 20 000 mẫu, d = 768.

| Phép làm trắng | ‖WᵀΣW − I‖_F/√d | cosine trung bình giữa x và h | tr Cov(x, h) |
|---|---|---|---|
| PCA | 5·10⁻¹⁴ | 0.002 | 1.1 |
| ZCA | 5·10⁻¹⁴ | **0.607** | **450.6** (lý thuyết Σ√λᵢ = 452.2) |
| ZCA nhân một phép quay ngẫu nhiên Q | 5·10⁻¹⁴ | 0.000 | 0.3 |

Cả ba phép đều làm trắng hoàn hảo, vì nghiệm W của WᵀΣW = I không duy nhất: nhân thêm bất kỳ Q trực giao nào vẫn thoả. Trong số đó, ZCA là phép duy nhất cho tr Cov(x, h) lớn nhất, tức là giữ h gần x nhất. Đây là lý do làm trắng nhóm chọn ZCA.

**Câu hỏi 2: trục có bị "đổi chỗ ngẫu nhiên" giữa hai batch không?** Thiết lập: d = 64, batch 256, 20 cặp batch, trị riêng được xếp thành từng cặp gần bằng nhau. Mỗi cặp batch cho hai phép làm trắng; ta áp cả hai lên cùng một tập kiểm tra rồi đo tương quan từng chiều giữa hai đầu ra.

| Phép làm trắng | tương quan có dấu | tương quan trị tuyệt đối |
|---|---|---|
| PCA | −0.001 | 0.13 |
| ZCA | 0.926 | 0.926 |

Với PCA, cùng một chiều đầu ra mang nghĩa khác nhau ở mỗi batch: trục bị đảo dấu và đổi chỗ. ZCA thì ổn định. Đây chính là hiện tượng "đổi trục ngẫu nhiên" mà paper nêu ở chú thích 2.

## A2–A3. Nên chọn kích thước nhóm thế nào? (T7) — hình `A2_A3_danh_doi_kich_thuoc_nhom.png`

Sai số đo là ‖Cov(H) − I‖_F/√d trên 5 000 mẫu ngoài batch. Tham số làm trắng được ước lượng từ một batch N mẫu, trung bình 3 batch. Cột "xấp xỉ khối" dùng Σ thật, nên phản ánh riêng cái giá của việc bỏ qua tương quan giữa các nhóm. Để so sánh, nếu không làm trắng gì thì sai số là 7.57.

| g (số chiều mỗi nhóm) | xấp xỉ khối (Σ thật) | N = 64 | N = 128 | N = 384 |
|---|---|---|---|---|
| 2 (paper) | 5.93 | 6.16 | 6.35 | 5.95 |
| 6 (code) | 4.56 | 5.56 | 4.95 | 4.60 |
| 24 | 2.68 | 5.08 | **3.59** | 2.96 |
| 48 | 1.95 | 13.6 | 3.80 | 2.34 |
| 96 | 1.38 | 3.5·10⁴ | 11.2 | **2.17** |
| 192 | 0.93 | 6.3·10⁴ | 2.3·10⁴ | 3.16 |
| 384 | 0.55 | 7.4·10⁴ | 3.8·10⁴ | 1.3·10³ |

Kết luận: có một **điểm cân bằng** giữa hai loại sai số.
- **g nhỏ** thì ước lượng tốt nhưng bỏ qua tương quan giữa các nhóm, nên sai số xấp xỉ lớn.
- **g lớn** thì xấp xỉ tốt, nhưng khi g ≥ N ma trận Σ̂ nhóm có hạng ≤ N − 1. Các trị riêng bằng 0 bị (λ + ε)^{-1/2} khuếch đại khoảng 300 lần, khiến sai số ngoài batch nổ (hình phải).
- g tốt nhất tăng theo N: khoảng 24 với N = 128, khoảng 96 với N = 384. Cả g = 2 của paper lẫn g = 6 của code đều nằm xa phía "nhóm nhỏ", tức là làm trắng rất yếu.

**Hoán vị có giúp khử tương quan không?** Ta xét hai cấu trúc tương quan giả định, cùng dùng Σ thật.

| g | kênh kề nhau: không hoán vị | kênh kề nhau: có hoán vị | kênh xa nhau (i ↔ i+384): không hoán vị | kênh xa nhau: có hoán vị |
|---|---|---|---|---|
| 2 | 0.92 | 1.58 | 0.80 | 0.80 |
| 6 | 0.42 | 1.56 | 0.80 | 0.80 |
| 24 | 0.00 | 1.47 | 0.80 | 0.79 |
| 96 | 0.00 | 1.13 | 0.80 | 0.75 |

Nếu không làm trắng thì sai số là 1.59 (kênh kề nhau) và 0.80 (kênh xa nhau).

Xác suất để hai kênh cố định rơi vào cùng một nhóm sau hoán vị:

| g | lý thuyết (g−1)/(d−1) | thực nghiệm (20 000 hoán vị) |
|---|---|---|
| 2 | 0.0013 | 0.0009 |
| 6 | 0.0065 | 0.0069 |
| 24 | 0.030 | 0.028 |
| 96 | 0.124 | 0.123 |

Số cách chia d kênh thành các nhóm g phần tử là d!/((g!)^{d/g}(d/g)!), khoảng 10^941 với g = 2 và 10^1303 với g = 6.

Kết luận:
- Paper lập luận rằng hoán vị giúp "khử tương quan tốt hơn". Lập luận này **yếu**: với nhóm nhỏ, mỗi cặp kênh chỉ được khử tương quan với xác suất (g−1)/(d−1) ≤ 0.7%.
- Nếu tương quan nằm ở các kênh kề nhau thì hoán vị còn **làm hại**.
- Giá trị thật của hoán vị nằm ở vai trò tạo nhiễu, xem A4. Cấu trúc tương quan thật của BERT sẽ được kiểm ở giai đoạn B.

## A4. SGW tạo ra bản dương đa dạng tới đâu? (T8, Eq. 11) — hình `A4_da_dang_ban_duong.png`

Thiết lập: batch N = 128, 10 lần lặp. Bản thứ hai được tạo bằng z' = z + σ·ξ, thay cho nhiễu dropout. Số trong bảng là cosine trung bình giữa hai bản dương. Ở mọi cấu hình, tỉ lệ nhận đúng bản dương trong batch (top-1) đều bằng 1.0, và cosine với mẫu âm ≈ −0.007.

| σ | Cách làm | g = 2 | g = 6 | g = 24 | g = 96 |
|---|---|---|---|---|---|
| 0 | không làm trắng | 1.000 | 1.000 | 1.000 | 1.000 |
| 0 | SGW, hai bản **chung** hoán vị (như code) | 1.000 | 1.000 | 1.000 | 1.000 |
| 0 | SGW, mỗi bản hoán vị **riêng** (như paper) | 0.985 | 0.948 | 0.893 | 0.781 |
| 0.3 | không làm trắng | 0.953 | 0.953 | 0.954 | 0.953 |
| 0.3 | làm trắng nhóm, không hoán vị | 0.947 | 0.940 | 0.917 | 0.834 |
| 0.3 | SGW chung hoán vị (code) | 0.947 | 0.940 | 0.917 | 0.836 |
| 0.3 | SGW hoán vị riêng (paper) | 0.934 | 0.897 | 0.830 | 0.700 |

Kết luận:
- Chỉ khi **mỗi bản dương có hoán vị riêng** thì SGW mới tạo thêm nhiễu. Độ mạnh của nhiễu tăng theo g: độ lệch tương đối ‖h − h'‖/‖h‖ từ 0.17 (g = 2) tới 0.66 (g = 96).
- Với cách code công bố đang làm (các bản của cùng một câu dùng chung hoán vị), kết quả **trùng với làm trắng nhóm không hoán vị**. Hoán vị khi đó không thêm chút đa dạng nào cho mẫu dương.
- Điều này mâu thuẫn với lời giải thích "tăng đa dạng mẫu dương" của paper, và cần được kiểm lại bằng huấn luyện thật ở giai đoạn C.

## A5. Hai dạng loss nhiều mẫu dương (T9, Eq. 7 và 8) — hình `A5_gradient_loss_nhieu_mau_duong.png`

Thiết lập: 3 mẫu dương với độ tương đồng s = (0.9, 0.7, 0.5), 63 mẫu âm có độ tương đồng ~ N(0.3, 0.1), τ = 0.05. Số trong bảng là ∂L/∂s_p: **giá trị âm nghĩa là kéo mẫu dương lại gần, dương nghĩa là đẩy ra xa**.

| Loss | s₁ = 0.9 (dễ) | s₂ = 0.7 | s₃ = 0.5 (khó) |
|---|---|---|---|
| Eq. 7, dạng code dùng (tổng cross-entropy từng bản) | −0.16 | −6.17 | **−19.21** |
| Eq. 8 đúng như in trong paper | **+19.48** | +0.72 | **+19.64** |
| Eq. 8 bỏ dấu trừ (dạng "tổng trong log" của SupCon) | −0.16 | −0.003 | −0.0001 |
| Eq. 8 đổi dấu số hạng đầu (lấy min mềm) | +19.47 | −0.003 | −19.63 |

Kết luận:
- **Eq. 8 như in trong paper có gradient dương với mọi mẫu dương, tức là nó đẩy mẫu dương ra xa.** Công thức này sai dấu.
- Nếu bỏ dấu trừ, loss chỉ kéo mẫu dương *dễ nhất*. Như vậy nhận xét "hard mining" của paper bị ngược: đây là tập trung vào mẫu dễ, không phải mẫu khó.
- Eq. 7 kéo mạnh nhất mẫu dương *khó nhất*. Điều này giải thích vì sao paper chọn Eq. 7.
- Bất đẳng thức Jensen −(1/m)Σ log a_p ≥ −log((1/m)Σ a_p) đúng trong cả 10 000 lần thử, không lần nào vi phạm.

## A6. Lan truyền ngược qua phân rã trị riêng (T10) — hình `A6_gradient_qua_eigh.png`

Ta tính gradient của L = ⟨G, Σ^{-1/2}⟩ theo Σ, với d = 8, theo hai cách:
- **Cách 1:** đi qua U và Λ riêng rẽ, giống autograd của `eigh`. Công thức chứa hệ số 1/(λⱼ − λᵢ).
- **Cách 2:** dùng tỉ sai phân ổn định (λᵢ^{-1/2} − λⱼ^{-1/2})/(λᵢ − λⱼ) = −1/(√λᵢ√λⱼ(√λᵢ + √λⱼ)).

Bảng dưới là sai số tương đối so với kết quả chính xác (float64, cách 2):

| Khoảng cách λ₁ − λ₂ | cách 1, float32 | cách 1, float64 | cách 2, float32 |
|---|---|---|---|
| 10⁻¹ | 6·10⁻⁷ | 2·10⁻¹⁵ | 1·10⁻⁷ |
| 10⁻³ | 2·10⁻⁴ | 3·10⁻¹³ | 2·10⁻⁷ |
| 10⁻⁵ | 1.4·10⁻² | 9·10⁻¹² | 2·10⁻⁷ |
| 10⁻⁷ | 0.68 | 2·10⁻⁹ | 2·10⁻⁷ |
| 0 | 1.21 | 0.05 | 2·10⁻⁷ |

Theo λ_min, chuẩn gradient tăng đúng theo λ_min^{-3/2}: 9.0 → 256 → 8 079 → … → 2.6·10⁸ khi λ_min đi từ 10⁻¹ xuống 10⁻⁶.

Kết luận:
- Bản thân hàm Σ ↦ Σ^{-1/2} trơn, kể cả khi có trị riêng trùng nhau. Nhưng nếu lan truyền ngược qua U và Λ riêng rẽ, các số hạng lớn cỡ 1/(λᵢ − λⱼ) phải triệt tiêu nhau, và ở float32 chúng triệt tiêu không chính xác: sai số lên tới 68% khi khoảng cách trị riêng là 10⁻⁷.
- Ngoài ra, gradient nổ theo λ_min^{-3/2}. Batch nhỏ thường có trị riêng gần 0 (A2), nên điều này dễ xảy ra.
- Hai điểm trên giải thích vì sao code công bố **cắt gradient qua W**.
- Nó cũng gợi ý hướng D2 (làm trắng lặp Newton–Schulz) hoặc dùng công thức tỉ sai phân.

---

## Giới hạn

- Dữ liệu là Gauss tổng hợp. Cấu trúc tương quan thật của vector BERT, và việc hoán vị có giúp gì trên đó hay không, cần kiểm bằng embedding thật ở giai đoạn B.
- Nhiễu dropout được thay bằng nhiễu Gauss đẳng hướng σ = 0.3. Đây chỉ là mô phỏng thô.
- Top-1 = 1.0 ở mọi cấu hình vì các mẫu âm tổng hợp gần như trực giao nhau. Trên dữ liệu thật, nhiễu mạnh (g lớn) có thể làm mất khả năng nhận ra bản dương.
- Chưa mô phỏng quá trình huấn luyện. A0 chỉ đo tác động *tức thời* của phép biến đổi; còn trong code, lúc kiểm tra SGW bị bỏ đi, nên tác dụng thật của nó phải đi qua gradient trong lúc huấn luyện.

---

## A7–A9. Bổ sung cho slide (10/12) — `python experiments/A_mo_phong_so/bo_sung.py`, 4 giây CPU, số liệu ở `ket_qua_bo_sung.json`

- **A7 (cận dưới InfoNCE):** cấu hình riêng một anchor đạt đúng cận log(1+(N−1)e^{−2/τ}); tối ưu cả batch (d = 16) thì cao hơn cận khi τ lớn (N = 64, τ = 1: 3,19 so với 2,25). Với τ = 0,05 loss ≈ 0 và log N − L chạm trần log N.
- **A8 (bổ đề đồng biến):** hoán vị trong nhóm, đổi thứ tự nhóm, hoặc cả hai: lệch ≤ 1,6·10⁻¹⁴; đổi cách chia nhóm: lệch tương đối 0,17–0,46; (QᵀΣQ)^{-1/2} = QᵀΣ^{-1/2}Q lệch ≤ 6·10⁻¹⁵, còn PCA lệch 1,2–1,7.
- **A9 (CI 95% bootstrap cặp, B = 2000, STS-B test 1 379 cặp):** WhitenedCSE công bố − SimCSE = +3,79 [2,54; 5,10]; `wcse_cbp` − `wcse_cls` = +0,23 [−0,06; 0,52] (chứa 0); SimCSE − BERT làm trắng = +15,69 [13,02; 18,47]. Điểm tái lập khớp giai đoạn B (76,85 và 80,65).
