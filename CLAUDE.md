# WhitenedCSE — đồ án CS115

Phân tích toán học bài báo WhitenedCSE (ACL 2023) và kiểm chứng bằng thí nghiệm. Hồ sơ dự án: `.claude/project.md`.
Kế hoạch: `docs/ke_hoach.md`.

- `experiments/<giai đoạn>/`: mỗi giai đoạn có `KET_QUA.md` riêng; `experiments/results.csv` + `experiments/runs/` cho các run GPU.
- `src/wcse_eval/`: code đánh giá (SentEval, MTEB, xuất embedding). `jobs/`: script job GPU. `kaggle_job.sh`: điểm vào notebook Kaggle (JOB=...).
- Chạy giai đoạn A (CPU): `python experiments/A_mo_phong_so/run.py`.
- Không chạy mô hình trên Mac; job GPU chạy Kaggle qua Research Hub. Artifact lên GitHub releases của repo này.
- Giao code cho Codex qua `tasks/` + `scripts/agents/delegate.sh` (luật trong `AGENTS.md`, `tasks/README.md`).
- Commit chỉ mang tên người dùng.
