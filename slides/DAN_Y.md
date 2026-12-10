# Dàn ý slide đồ án CS115 — WhitenedCSE

Nội dung chữ và công thức của từng slide đã nằm sẵn trong [main.tex](main.tex). File này ghi **mạch trình bày**, **hình/video cần làm** và **thực nghiệm còn thiếu**.

## Mạch trình bày

Mỗi thành phần toán đi theo đúng một khuôn: **định nghĩa → phân tích/chứng minh → hình minh hoạ → slide "Thực nghiệm"** (Câu hỏi → Thiết lập → Kết quả → Kết luận). Người nghe luôn thấy mỗi mệnh đề toán được kiểm bằng số ngay sau đó.

| Phần | Slide | Thành phần toán | Thực nghiệm đi kèm | Trạng thái |
|---|---|---|---|---|
| 1. Bài toán | 4–8 | cosine, dị hướng, quy trình, bản đồ thành phần | — | xong chữ |
| 2. InfoNCE | 10–15 | dropout, cross-entropy, log-sum-exp, gradient, τ, cận loss và cận thông tin | TN1a cận dưới = A7, TN1b tái lập SimCSE (xong) | xong |
| 3. Khớp & đều | 17–19 | nhân Gauss trên mặt cầu, InfoNCE → khớp + đều | TN2 hình học B4 (xong) | xong |
| 4. PCA/ZCA | 21–24 | sửa Eq. 2, nghiệm Σ^{-1/2}Q, định lý ZCA tối ưu (Procrustes) | TN3 = A1 (xong) | xong |
| 5. Làm trắng nhóm | 26–28 | ma trận khối chéo, giới hạn hạng, đánh đổi | TN4 = A2 (xong) | xong |
| 6. Hoán vị | 30–34 | ma trận hoán vị, bổ đề đồng biến, đếm d!/((g!)^k k!), xác suất (g−1)/(d−1), Eq. 11 | TN5 = A3 + B5 + A4, bổ đề = A8 (xong) | xong |
| 7. Loss nhiều mẫu dương | 36–38 | Eq. 7/8, Jensen, gradient, Eq. 8 sai dấu | TN6 = A5 (xong) | xong |
| 8. Đạo hàm qua Σ^{-1/2} | 40–42 | Daleckii–Krein, tỉ sai phân, λ_min^{-3/2}, Eq. 13 | TN7 = A6 (xong) | xong |
| 9. Thống kê | 44 | Spearman, bootstrap CI | A9: CI STS-B (xong) | xong |
| 10. Phản biện | 46–50 | lỗi toán, số liệu, mã nguồn | TN8 checkpoint (xong), TN9 MTEB (xong) | xong |
| 11. Huấn luyện lại | 52–54 | công thức đóng √A 2×2 | TN10 = C1, TN11 = C2 | **chờ chạy GPU** |
| 12. Mở rộng | 56–58 | Newton–Schulz, phép quay Haar qua QR | TN12 = D1 + D2 | **chờ chạy GPU** |
| 13. Minh bạch | 60–61 | — | demo chạy A trên lớp | xong chữ |
| 14. Kết luận | 63–65 | — | — | sửa khi có C/D |
| Phụ lục | 66–67 | chứng minh cận thông tin, cấu hình | — | điền cấu hình sau C |

Tổng khoảng 65 slide (tính cả slide mục lục tự sinh). Nếu bị giới hạn thời gian (≈20 phút), giữ phần 2–8 và 10, gộp 11–12 thành 1 slide "đang chạy", đưa phản biện mã nguồn vào phụ lục.

## Hình/video cần làm (ô xám `[HÌNH/VIDEO CẦN LÀM]` trong slide)

Ưu tiên theo mức "đáng tiền" khi chấm. Video làm bằng **Manim** (Python, xuất mp4/gif, chạy CPU nhẹ); hình tĩnh bằng matplotlib.

| # | Slide | Nội dung | Loại | Dữ liệu |
|---|---|---|---|---|
| V1 | PCA/ZCA (22) | Elip → PCA (tròn nhưng xoay/lật) → ZCA (tròn, giữ hướng); 3 batch để thấy PCA đổi trục | **video** | Gauss 2D |
| V2 | Hoán vị (30) | Vector 12 ô màu: xáo → chia nhóm → làm trắng → trả thứ tự; 3 hoán vị cho 3 mẫu dương | **video** | minh hoạ |
| V3 | τ (13) | Thanh trượt τ: cột softmax co về mẫu âm khó nhất | **video** | minh hoạ |
| V4 | Khớp & đều (18) | 200 điểm trên S² trải đều dần theo ℓ_uniform | **video** | tối ưu thật |
| V5 | Quy trình (6) | Một batch đi qua BERT → SGW → loss (vẽ lại Hình 2) | video | minh hoạ |
| H1 | Bài toán (4) | Nón hẹp BERT vs đều, PCA 3D của embedding thật | hình | release `b-eval` |
| H2 | Làm trắng nhóm (26) | 3 bản đồ nhiệt hiệp phương sai: trước / theo nhóm / toàn phần | hình | embedding thật |
| H3 | Khớp & đều (19) | Mặt phẳng (ℓ_uniform, ℓ_align), mỗi mô hình một điểm | hình | B4 |
| H4 | Bootstrap (44) | Tần suất Δ^(b), vùng CI 95%, vạch 0 | hình | **xong: A9_bootstrap_stsb.png** |
| H5 | Dropout (10) | Hai mặt nạ dropout → hai vector gần nhau | hình | minh hoạ |
| H6 | Newton–Schulz (56) | Sai số theo số bước, so `eigh` | hình | CPU |
| H7 | Quay trực giao (57) | Hoán vị vs phép quay trên cùng vector | video ngắn | minh hoạ |
| H8 | C1 (53) | STS-B dev theo bước, 3 seed | hình | C1 |

Hình đã có sẵn (đã chép vào `figures/`): `A2_A3_danh_doi_kich_thuoc_nhom.png`, `A5_gradient_loss_nhieu_mau_duong.png`, `A6_gradient_qua_eigh.png` (đã đặt vào slide), `A0_pho_va_do_deu.png`, `A4_da_dang_ban_duong.png`, `B_pho_tri_rieng.png` (dùng thêm nếu cần).

## Thực nghiệm còn thiếu để slide đủ "lý thuyết nào cũng có kiểm chứng"

| Việc | Nằm ở slide | Chạy ở đâu | Ghi chú |
|---|---|---|---|
| TN1a: tối ưu trực tiếp N vector, so loss nhỏ nhất với log(1+(N−1)e^{−2/τ}) | 15 | Mac CPU, vài giây | bổ sung vào `experiments/A_mo_phong_so/run.py` |
| Kiểm bổ đề đồng biến bằng số: hoán vị trong nhóm không đổi đầu ra SGW | 31 | Mac CPU | cùng file trên |
| CI 95% bootstrap cho Δ của B1 và MTEB | 49–50 | Mac CPU | từ điểm từng cặp câu trong release `b-eval` |
| C1 (3 seed), C2 (ablation) | 53–54 | Kaggle | theo `docs/ke_hoach.md` |
| D1 + D2 | 58 | Kaggle | theo `docs/ke_hoach.md` |

## Lưu ý khi thiết kế

- Số liệu trong slide lấy đúng từ `experiments/*/KET_QUA.md`; ô `xx,xx` và tiêu đề `[CHỜ …]` là chỗ chờ kết quả C/D.
- Slide Thực nghiệm 5, 8, 9 khá dày: có thể tách mỗi bảng thành một slide.
- Video nhúng vào Beamer: `\movie[width=…]{}{v1.mp4}` (gói `multimedia`, chỉ chạy trong Adobe Reader/Okular). Cách chắc hơn: đặt ảnh tĩnh khung đầu và chèn liên kết `\href` tới file video, hoặc trình chiếu video riêng.
