# Nguồn hình vẽ cho bộ slide (`slides/figure_sources/`)

Thư mục này lưu các tệp nguồn gốc (PowerPoint `.pptx`, kịch bản sinh hình `.py`) dùng để tạo và chỉnh sửa các hình minh họa trong `slides/figures/` và trên Overleaf.

| Hình chèn trên slide (`slides/figures/`) | Tệp nguồn chỉnh sửa | Ghi chú |
| :--- | :--- | :--- |
| `H0_ma_hoa_1.png`, `H0_ma_hoa_2.png` | `H0_ma_hoa_cau.pptx` · `ve_so_do_pptx.py` · `xuat_png_h0.py` | Slide 3 — Sơ đồ mã hóa câu qua `Encoder` và so sánh độ tương đồng `sim` |
| `H0_dong_deu_can_chinh.png` | `H0_dong_deu_can_chinh.pptx` · `ve_dong_deu_can_chinh_pptx.py` · `xuat_png_h0.py` | Slide 4 — Hai hình tròn tối giản minh họa Tính đồng đều & Tính căn chỉnh |
| `paper_fig1.png`, `paper_fig1_1x4.png` | Zhuo et al. (ACL 2023), Hình 1 | Minh họa khái niệm 4 hướng (PLM gốc, Contrastive, Whitening, WhitenedCSE) |
| `H1_hau_qua_cosine.png`, `H1_non_hep_3d.png`, `B_pho_tri_rieng.png` | Dữ liệu thực nghiệm Giai đoạn B (`experiments/B_mo_hinh_co_san/`) | Đo trên 3.000 câu STS-B dev và 20.000 câu Wiki-1M |
| `H1_nguyen_nhan_di_huong.png` | `ve_di_huong_theo_tang.py` · `experiments/B_mo_hinh_co_san/layer_anisotropy.py` · `layer_anisotropy.json` | Slide 6 — Thực nghiệm 13 tầng (`0 → 12`) trên 3.000 câu STS-B dev so sánh BERT-base và SimCSE |
