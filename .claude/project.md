# Project profile
- hub_project: whitenedcse
- github: NgocNhoNguyen2605n/WhitenedCSE-CS115
- release_repo: NgocNhoNguyen2605n/WhitenedCSE-CS115
- language: vi (báo cáo, ghi chép, run card)
- venue: đồ án môn CS115 (Toán cho KHMT), UIT – ĐHQG-HCM
- deadlines: TODO (hạn nộp báo cáo / thuyết trình)

## Task
Phân tích toán học bài báo WhitenedCSE (ACL 2023): học tương phản + làm trắng nhóm có hoán vị (SGW) cho biểu diễn câu.
Giai đoạn: A mô phỏng số (CPU) → B chấm mô hình có sẵn → C tự cài lại + huấn luyện → D biến thể mới. Kế hoạch: docs/ke_hoach.md.

## Evaluation
- primary_metric: trung bình Spearman ×100 trên 7 bộ STS (STS12–16, STS-B, SICK-R), SentEval kiểu SimCSE (STS12–16 "all", STS-B/SICK test)
- splits: STS-B dev = chọn checkpoint (giai đoạn C, như paper); 7 bộ STS test + 7 bộ chuyển giao + MTEB nhỏ = chỉ để báo
- official_eval: SentEval bản sửa của SimCSE (src/wcse_eval/run_senteval.py)
- baseline: số trong paper — BERT first-last avg 56.70, SimCSE 76.25, WhitenedCSE 78.78 (BERT-base)
- results_table: experiments/results.csv
- record_command: TODO (khi có run đầu tiên)
- run_cards: experiments/runs/<run_id>/README.md ; kết quả từng giai đoạn ở experiments/<giai đoạn>/KET_QUA.md

## Compute
- kaggle_notebook: nnnho2605/whitenedcse-cs115 (T4 x2, share group, secrets hub-secrets) ; launch: `python3 scripts/kaggle.py launch <acc> --ref nnnho2605/whitenedcse-cs115 --set JOB=b_eval ...` ; entry kaggle_job.sh ; switches JOB= (smoke | b_eval), VARIANTS=, SMOKE=
- colab_jobs: none
- split_axes: theo biến thể mô hình (mỗi phiên 2 GPU chạy song song 2 hàng đợi biến thể)
- **image GPU bắt buộc**: notebook mới bị Kaggle gán image CPU (torch +cpu, không driver NVIDIA; v2–v4 chạy CPU/lỗi 30/11) → launch bằng `hub.kaggle.launch(..., docker_image="gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435", machine="t4")` (image của notebook reteco); job tự dừng mã 4 nếu không thấy GPU
- preflight: model id + revision HF (ghi vào meta.json), chế độ pooling, commit SimCSE/SentEval đã ghim, seed 1111 cho SentEval, tên release

## Artifacts (must exist in release_repo after each GPU run)
- giai đoạn B → release `b-eval`: <variant>.tar.gz gồm kết quả SentEval STS + chuyển giao, kết quả MTEB, embedding STS-B + wiki 20k (fp16), meta.json
- giai đoạn C → checkpoint được chọn, embedding, kết quả mọi split, config/commit/summary
- Token GitHub trên Kaggle có thể không tạo được release → tạo release từ Mac trước khi launch

## Notes
- hub_notes: notes.py whitenedcse add --day --title "DD/MM · <tên>"
- docs_dir: docs/
- paper_template: TODO
