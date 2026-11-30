# Run 2026-11-30_b-eval — Giai đoạn B: chấm 6 biến thể mô hình có sẵn

- **Mục đích:** tái lập số trong paper (STS, chuyển giao), thử ngoài STS (6 tác vụ MTEB), xuất embedding để phân tích hình học.
- **Code:** commit `50b9d98`; job `JOB=b_eval` (`jobs/run_b_eval.sh`), SentEval của SimCSE ghim ở `102d450`, `mteb==2.27.14`.
- **Phiên Kaggle** (notebook `nnnho2605/whitenedcse-cs115`, 2×T4, image GPU được ghim): v8 main (`bert_cls`, `bert_avgfl`), v9 hoaithu (`bert_whiten`, `simcse`), v10 khanghunter (`wcse_cbp`, `wcse_cls`); mỗi phiên khoảng 165 phút.
- **Các lần chạy lỗi trước đó:**
  - v2–v4: notebook mới bị gán image Docker bản CPU;
  - v2: checkpoint WhitenedCSE nằm trong thư mục con;
  - v7: `inspect.getargspec` đã bị gỡ khỏi Python 3.13.
- **Artifact:** release `b-eval` (6 file `<variant>.tar.gz`: `senteval.json`, `mteb.json` + `mteb_raw/`, embedding wiki 20k + STS-B dev/test ở fp16, `meta.json`, log). Bản giải nén trên Mac nằm ở `outputs/b_eval/` (không đưa vào git).
- **Kết quả:** `experiments/B_mo_hinh_co_san/KET_QUA.md`; các dòng `2026-11-30_b-eval` trong `experiments/results.csv`.
- **Chọn lựa:** không có. Đây là phép chấm mô hình cố định, không chọn checkpoint hay siêu tham số nào.
