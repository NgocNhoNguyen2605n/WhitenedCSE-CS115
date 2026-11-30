# Kế hoạch project CS115 — Phân tích toán học WhitenedCSE (ACL 2023)

*Bản 2 (30/11/2026): cập nhật theo góp ý phản biện và kết quả giai đoạn A.*

- **Paper:** *WhitenedCSE: Whitening-based Contrastive Learning of Sentence Embeddings* (Zhuo và cs., ACL 2023, tr. 12135–12148).
- **Code chính thức:** https://github.com/SupstarZh/WhitenedCSE (commit `65fe70a`, 12/09/2023), dựa trên code SimCSE.
- **Mô hình đã huấn luyện sẵn:** `SupstarZh/whitenedcse-bert-base`, `SupstarZh/whitenedcse-bert-large` (HuggingFace).

**Ba việc đã chốt trước khi vào tuần 1:**
1. Khi tự cài lại, dùng làm bản chính đúng điều paper mô tả: **chạy BERT 1 lần rồi lặp SGW m lần**. Cách của code (chạy BERT nhiều lần) chỉ dùng làm ablation.
2. Phần sáng tạo gồm **D2 (Newton–Schulz) + D1 (phép quay trực giao)**, cộng thêm **D4 thu nhỏ** (vài tác vụ MTEB, chỉ chấm điểm).
3. Thu gọn T1–T3 và T12–T13, dồn sức chứng minh cho T4–T10 và chương phản biện paper–code.

---

## 0. Pipeline

**Theo paper** (Mục 3.1 và chú thích Hình 2):

```
câu x ──► BERT f_θ(x, γ)        CHẠY 1 LẦN (γ = mặt nạ dropout)
        ──► vector [CLS]  z ∈ R^768
        ──► lặp m lần SGW, mỗi lần một hoán vị P_p mới:
               P_p → chia k nhóm → ZCA từng nhóm → P_pᵀ      ⇒  h_{i,1}, …, h_{i,m}
        ──► Linear 768×768 + tanh
        ──► loss tương phản nhiều mẫu dương (Eq. 7), τ = 0.05
```

Paper nhấn mạnh rằng sinh thêm mẫu dương bằng SGW gần như không tốn chi phí ("very slight computational overhead"), vì không phải chạy BERT thêm.

**Theo code công bố:**
- Câu được nhân đôi giống SimCSE, nên BERT chạy 2 lần với 2 mặt nạ dropout khác nhau.
- Batch được cắt thành 3 đoạn, mỗi đoạn một hoán vị, nên các bản của cùng một câu phần lớn dùng chung hoán vị.
- Lúc kiểm tra (`--mlp_only_train`), cả SGW lẫn MLP đều bị bỏ.

Hệ quả, đã kiểm bằng số ở A4: nếu chạy BERT 1 lần mà các bản dùng chung hoán vị thì các bản dương **giống hệt nhau** (cosine = 1), và loss mất tác dụng kéo các bản dương lại gần nhau.

**Đánh giá:** cosine giữa hai câu, rồi tính Spearman với điểm người chấm trên 7 bộ STS; hồi quy logistic trên 7 bộ chuyển giao; thêm vài tác vụ MTEB (D4).

---

## 1. Bản đồ thành phần toán — trọng tâm là T4–T10

| # | Thành phần | Công cụ toán | Mức độ trình bày |
|---|---|---|---|
| T1–T3 (gộp) | Biểu diễn câu; dropout làm nhiễu; cosine và nhiệt độ τ | Hình học vector, nón dị hướng, nhiễu Bernoulli, softmax có nhiệt độ | Ngắn: định nghĩa + 1 hình (A0) |
| **T4** | Loss InfoNCE (Eq. 1) | Cross-entropy, log-sum-exp, cận dưới I(X;Y) ≥ log N − L | Chứng minh đầy đủ (xem lưu ý bên dưới) |
| **T5** | Khớp & đều (Eq. 9–10) | Nhân Gauss trên mặt cầu S^{d−1} | Phác hoạ: InfoNCE ≈ ℓ_align + ℓ_uniform khi N → ∞ |
| **T6** | Làm trắng PCA / ZCA (Eq. 2–4) | Phân rã trị riêng, Σ^{-1/2}, nghiệm không duy nhất W = Σ^{-1/2}Q | **Định lý:** ZCA là nghiệm tối ưu (xem bên dưới) |
| **T7** | Làm trắng theo nhóm (Eq. 5) | Ma trận khối chéo, hạng ≤ N−1, số điều kiện | Chứng minh giới hạn hạng; đánh đổi theo kích thước nhóm (A2–A3) |
| **T8** | Hoán vị ngẫu nhiên (Eq. 6, 11) | Ma trận hoán vị, tổ hợp | **Bổ đề:** ZCA đồng biến với phép trực giao (xem bên dưới) |
| **T9** | Loss nhiều mẫu dương (Eq. 7, 8) | Jensen, log-sum-exp như max/min mềm, SupCon | Gradient từng dạng loss (A5), chỉ ra Eq. 8 sai dấu |
| **T10** | Lan truyền ngược qua phân rã trị riêng | Công thức Daleckii–Krein, tỉ sai phân | Phân biệt tính trơn của hàm với sự bất ổn của thuật toán (A6) |
| T11 | Ước lượng động lượng (Eq. 13) | Trung bình trượt mũ | Ngắn; nêu rằng code không dùng |
| T12 | Đánh giá | Spearman ρ, **bootstrap CI** | Chỉ tập trung vào ý nghĩa thống kê |
| T13 | AdamW, lịch học | — | Đưa vào phần cấu hình thí nghiệm, không tách thành mục toán riêng |

**Chi tiết các chứng minh trọng tâm**

- **T4 — cận InfoNCE.** N tính cả mẫu dương. Vì cosine bị chặn trong [−1, 1], logit nằm trong [−1/τ, 1/τ], nên loss có cận dưới log(1 + (N−1)e^{−2/τ}). Cận thông tin tương hỗ vì thế bão hoà nếu τ không đủ nhỏ, và không bao giờ vượt log N.
- **T6 — ZCA tối ưu.** Xét bài toán min E‖x − h‖² với ràng buộc Cov(h) = I (dữ liệu đã trừ trung bình). Đặt W = Σ^{-1/2}Q, bài toán quy về max tr(Σ^{1/2}Q) = max tr(Λ^{1/2}Q') trên Q' ∈ O(d). Đây là bài toán Orthogonal Procrustes, cực đại đạt tại Q' = I, tức là W = Σ^{-1/2} (ZCA). A1 đã kiểm bằng số: 450.6 so với lý thuyết Σ√λᵢ = 452.2.
- **T8 — bổ đề đồng biến.** Với mọi Q trực giao, (QᵀΣQ)^{-1/2} = QᵀΣ^{-1/2}Q. Áp dụng cho các phép hoán vị bên trong một nhóm và các phép đổi thứ tự giữa các nhóm, ta thấy kết quả SGW chỉ phụ thuộc vào **cách chia không thứ tự** các kênh thành nhóm. Vì vậy số phép biến đổi SGW khác nhau đúng bằng d!/((g!)^k·k!). PCA không có tính chất này, nối lại với hiện tượng đổi trục ở A1.
- **T10 — đạo hàm qua phân rã trị riêng.** Hàm Σ ↦ Σ^{-1/2} trơn kể cả khi có trị riêng trùng nhau, vì tỉ sai phân (λᵢ^{-1/2} − λⱼ^{-1/2})/(λᵢ − λⱼ) hội tụ về −½λᵢ^{-3/2}. Gradient bùng nổ chỉ vì autograd vi phân qua U và Λ riêng rẽ (có hệ số 1/(λᵢ − λⱼ)), và vì λ_min → 0 khi N ≤ g. Đây là cầu nối sang hướng D2.

---

## 2. Lỗi và điểm thiếu nhất quán trong paper (chương phản biện)

**Lỗi toán**

1. **Eq. 2 sai chiều ma trận.** Z ∈ R^{N×d} và W ∈ R^{d×d}, nên ZᵀW không xác định. Đúng phải là H = Z̄W, với Σ = Z̄ᵀZ̄/N và Z̄ là Z đã trừ trung bình.
2. **Eq. 8 tối ưu ngược chiều.** Cực tiểu −log Σ_p e^{−s_p/τ} tương đương cực đại Σ_p e^{−s_p/τ}, tức là đẩy mẫu dương ra xa. A5 đã xác nhận: mọi ∂L/∂s_p đều dương. Ngoài ra:
   - Nếu bỏ dấu trừ, loss chỉ tập trung vào mẫu dương **dễ nhất**, nên nhận xét "hard mining" của paper bị ngược.
   - λ_m đặt trong log chỉ sinh hằng số cộng log λ_m, đạo hàm bằng 0. Ở Eq. 7, λ_m chỉ là hệ số nhân learning rate.
   - Mẫu số của cả Eq. 7 và Eq. 8 thiếu chỉ số góc nhìn p.
3. **Eq. 11 lỏng lẻo.** Paper viết "W − 1" (phải là I). Nhiễu ε phụ thuộc toàn batch và hoán vị, không phải nhiễu độc lập cho từng câu.
4. **Lập luận ở Mục 3.2.3 sai.** Paper cho rằng học tương phản "không đẩy các mẫu âm ra xa nhau". Thực tế, trong InfoNCE theo batch, mỗi mẫu lần lượt làm anchor, nên hai mẫu âm bất kỳ vẫn đẩy nhau trực tiếp. Phần bổ sung thật sự giữa hai cơ chế nằm ở hình học:
   - InfoNCE đẩy *cục bộ, phi tuyến* trên mặt cầu, và bị chi phối bởi các mẫu âm khó vì τ nhỏ.
   - Làm trắng khử *tương quan tuyến tính bậc hai* một cách *toàn cục* trong R^d, và tác dụng ngay lập tức.
   - A0 thêm một chi tiết: phần lớn mức "đều hơn" đến từ việc trừ trung bình.

**Cấu hình và số liệu không nhất quán**

5. **"Group size" hay số nhóm?** Paper nói "group size 384", nhưng chữ k lại là số nhóm. Code mặc định `num_groups=128`.
6. **BERT-large:** d = 1024 không chia hết cho 384, dù hiểu 384 là số nhóm hay kích thước nhóm.
7. **Bảng 2:** ArcCSE đạt 99.58 trên SUBJ (các mô hình khác chỉ 94–96) và số này vẫn được tính vào trung bình 86.12. Bản base và large có giá trị SUBJ và MRPC giống hệt nhau, nhiều khả năng là lỗi chép số.
8. **Baseline biến mất:** MixCSE được liệt kê trong phần baseline, RoBERTa-large được cấu hình ở Mục 4.1, nhưng cả hai không có trong Bảng 1–2.
9. **Ký hiệu:** Bảng 6 dùng k cho số mẫu dương, trùng với ký hiệu số nhóm.
10. **Bảng 4:** hàng "w/o shuffled" gần như hằng số (77.42–77.47) với mọi kích thước nhóm, đáng ngờ.
11. **Không báo nhiều seed hay độ lệch chuẩn,** dù Checklist C3 khai là có. Mức +0.12 ở Bảng 6 nằm trong nhiễu giữa các seed.

## 3. Đối chiếu code với paper

| Điểm | Paper nói | Code thực tế | Hệ quả |
|---|---|---|---|
| Chạy được không | — | Lỗi cú pháp ở `models.py:52`; thiếu module `whiten_norm`, `whitening`; tham số `--num_pos` không được khai báo | Phải tự cài lại |
| **Số lượt chạy BERT** | 1 lượt, lặp SGW m lần | 2 lượt (nhân đôi câu, dropout khác nhau) | Trộn hai nguồn nhiễu là dropout và SGW, chi phí tính toán gấp đôi |
| Số mẫu dương m = 3 | 3 | Dữ liệu chỉ cho `num_sent = 2`, nhưng loss lại dùng `z3` | Không tái lập được m = 3 |
| Hoán vị cho từng bản dương | Mỗi bản một hoán vị riêng | Cắt batch thành 3 đoạn, mỗi đoạn một hoán vị; các bản của cùng một câu phần lớn chung hoán vị | A4: hoán vị không thêm đa dạng nào |
| Gradient qua W | Không nói | `torch.tensor(covs)` cắt gradient | Tránh được bất ổn ở T10; sẽ so sánh trong ablation |
| Eq. 13 (thống kê động lượng) | Có | Không bao giờ cập nhật | Eq. 13 không được dùng |
| Biểu diễn lúc kiểm tra | Đầu ra lớp MLP (có SGW) | `--mlp_only_train`: chỉ lấy [CLS] | SGW chỉ tác động qua gradient lúc huấn luyện |
| Siêu tham số | lr 3e-5, batch 64 | lr 1e-5, batch 128, fp16 | Ghi rõ cấu hình mình dùng |
| Thư viện | — | `torch.symeig` đã bị gỡ khỏi PyTorch 2.x; không có ε; tính trên CPU | Dùng `torch.linalg.eigh` theo lô trên GPU, thêm ε |

---

## 4. Thí nghiệm

### Giai đoạn A — XONG (30/11)
Kết quả nằm ở [experiments/A_mo_phong_so/KET_QUA.md](../experiments/A_mo_phong_so/KET_QUA.md), gồm A0–A6: độ đều, PCA/ZCA, đánh đổi kích thước nhóm, đa dạng bản dương, gradient của hai dạng loss, gradient qua phân rã trị riêng.

Bổ sung nhỏ, chạy CPU: kiểm bằng số bổ đề đồng biến ở T8 (hoán vị bên trong nhóm không làm đổi đầu ra SGW) và cận dưới của loss ở T4.

### Giai đoạn B — Chấm mô hình có sẵn (GPU Kaggle, rẻ)
- **B1.** Chấm 7 bộ STS và 7 bộ chuyển giao cho 4 mô hình: BERT gốc, BERT làm trắng hậu kỳ, SimCSE, WhitenedCSE (checkpoint công bố). Riêng checkpoint WhitenedCSE chấm ở **cả hai chế độ `cls` và `cls_before_pooler`**. Lưu ý: checkpoint là BertModel thuần, không chứa SGW, nên phép so sánh này chỉ kiểm phần MLP.
- **B2.** Phân tích hình học trên cùng 4 mô hình: ℓ_align, ℓ_uniform, cosine trung bình, phổ trị riêng, hạng hiệu dụng. Thêm **cấu trúc tương quan thật giữa các kênh** của vector BERT, để biết hoán vị có giúp gì trên dữ liệu thật (A3 chỉ dùng dữ liệu giả định).
- **B3 (D4 thu nhỏ).** Chấm 4–5 tác vụ MTEB nhỏ (một tác vụ phân cụm, một phân loại, một truy hồi nhỏ như SciFact) cho cùng 4 mô hình.

### Giai đoạn C — Tự cài lại và huấn luyện (GPU Kaggle 2×T4)
- **C0. Cài lại sạch.**
  - SGW theo lô: tensor (k, N, g), `torch.linalg.eigh` theo lô trên GPU, có ε. Với g = 2, dùng công thức đóng: với ma trận A cỡ 2×2 đối xứng xác định dương, √A = (A + √det A · I)/√(tr A + 2√det A).
  - Kiểm tra trên CPU với mẫu nhỏ: mỗi nhóm có Cov ≈ I; Pᵀ đúng là nghịch đảo của P; mỗi bản dương có hoán vị riêng; số dòng đúng.
- **C1. Bản chính:** WhitenedCSE (BERT 1 lượt + 3 lượt SGW, đúng như paper) so với SimCSE. BERT-base, 1M câu Wikipedia, **3 seed**. Chọn checkpoint trên STS-B dev mỗi 125 bước như paper, báo kết quả test kèm khoảng tin cậy bootstrap của Δ.
- **C2. Ablation.** Tập con 100k câu, **batch 64** (khoảng 1 560 bước), 2 seed. Các trục so sánh:
  - **số lượt BERT:** 1 lượt + m SGW (paper) / m lượt + m SGW (code) / m lượt không SGW;
  - có hoặc không hoán vị; hoán vị chung (như code) hay riêng từng bản (như paper);
  - số nhóm ∈ {32, 128, 384}; m ∈ {2, 3, 4};
  - có hoặc không cắt gradient qua W.

### Giai đoạn D — Phần sáng tạo (đã chốt)
- **D2. Làm trắng lặp Newton–Schulz.** Không cần phân rã trị riêng, khả vi và ổn định, nối trực tiếp với T10. So sánh với ZCA dùng `eigh`: độ trắng, thời gian chạy, STS.
- **D1. Thay hoán vị bằng phép quay trực giao ngẫu nhiên** (hoán vị là trường hợp riêng của ma trận trực giao). Lấy mẫu bằng QR của ma trận Gauss; chi phí vài mili giây trên GPU, không đáng kể so với một lượt BERT. Biến đổi Walsh–Hadamard nhanh cần d là luỹ thừa của 2, mà 768 = 3·256, nên chỉ ghi chú. Liên hệ với bổ đề T8: phép quay trộn *mọi* kênh, nên tạo nhiễu khác bản chất so với hoán vị.
- **D4. MTEB thu nhỏ:** làm ở B3 cho mô hình có sẵn, rồi chấm lại cho mô hình C1 và D1/D2.
- **D3 (nếu dư thời gian). Co ngót Ledoit–Wolf (Σ̂ + αI).** So sánh công bằng với làm trắng nhóm *không hoán vị, m = 2* để tách riêng bài toán N < d.
- Bỏ D5 (tiếng Việt).

**Ước lượng GPU:** B ≈ 2 giờ; C1 ≈ 6 lần chạy × 2 giờ; C2 ≈ 24 lần × 20–25 phút; D ≈ 6 lần × 25 phút. Tổng khoảng 25–30 giờ T4.

---

## 5. Cấu trúc báo cáo

1. Giới thiệu: biểu diễn câu, khớp và đều (gộp T1–T3).
2. Học tương phản: T4, T5, T9.
3. Làm trắng: T6, T7, T8 (kèm bổ đề), T10, T11.
4. **Phản biện paper và code** (mục 2–3 ở trên).
5. Thí nghiệm A → B → C → D. Mỗi bảng trả lời một câu hỏi, có cột Δ và khoảng tin cậy.
6. Kết luận và giới hạn. Phụ lục: cấu hình thí nghiệm (có T13), kiểm tra bất biến.

## 6. Lịch làm việc

| Tuần | Việc | Sản phẩm |
|---|---|---|
| 1 | ~~Giai đoạn A~~ (xong); viết chứng minh T4–T10; chạy B1–B3 | Chương 2–3 bản nháp, bảng tái lập, hình học BERT thật |
| 2 | C0: cài lại và kiểm thử trên CPU; chạy C1 | Bảng chính với 3 seed |
| 3 | C2: ablation | Bảng ablation |
| 4 | D2 + D1, chấm MTEB | Phần sáng tạo |
| 5 | Viết báo cáo và slide | Báo cáo hoàn chỉnh |
