# AGENTS.md — luật cho agent phụ (Codex, Antigravity)

Đọc `tasks/README.md` và file task của bạn trước. Tóm tắt:
- Chỉ sửa các file ghi trong "Files you may change". Không commit, push, đổi nhánh hay tạo release.
- Không chạy mô hình thật trên máy Mac này (không tải BERT/SimCSE, không encode thật). Test CPU dùng mô hình BERT
  ngẫu nhiên siêu nhỏ tạo tại chỗ và dữ liệu giả nhỏ.
- Không sửa `docs/`, `experiments/A_mo_phong_so/`, `experiments/results.csv`, `experiments/runs/`.
- Không đọc hay in bí mật (`~/.kaggle`, `GITHUB_TOKEN`, `HF_TOKEN`, `.env`).
- Chạy Done check của task, dán output thật vào `tasks/<id>.REPORT.md`.
