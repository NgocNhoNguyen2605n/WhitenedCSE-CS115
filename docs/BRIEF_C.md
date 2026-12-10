# Brief GPU cho giai đoạn C và D

Chạy phiên kiểm tra trước, rồi lần lượt C1, C2 và D. Mỗi phiên dùng một máy Kaggle 2 × T4. Mỗi GPU xử lý một lượt độc lập, tự tải BERT-base uncased, huấn luyện một epoch với batch 64, tối đa 32 token và chọn checkpoint theo Spearman STS-B dev mỗi 125 bước. Data wiki1m và SentEval dùng chung trong phiên. Chạy phiên kiểm tra tới 60 bước và chấm dev sau mỗi 30 bước.

## Thời gian dự kiến

- C1 có 15.625 bước huấn luyện mỗi lượt. Giả sử 0,45 giây/bước và thêm 30 phút cho tải dữ liệu, chấm định kỳ, ghi checkpoint và đóng gói, mỗi phiên hai lượt song song mất khoảng 2 giờ 27 phút.
- C2 có 1.563 bước mỗi lượt. Với 0,45–1,2 giây/bước và thêm 15 phút, mỗi phiên mất khoảng 27–47 phút. Mức cao dành cho nhiều lượt BERT và gradient qua phân rã trị riêng.
- D cũng có 15.625 bước mỗi lượt. Với 0,45–1,2 giây/bước và thêm 30 phút, mỗi phiên mất khoảng 2 giờ 27 phút đến 5 giờ 43 phút.
- Kiểm tra mốc 11 giờ theo lượt chậm nhất trong phiên. Với 30 phút phụ phí, lượt 1M cần trung bình không quá 2,42 giây/bước. Dùng thời gian phiên kiểm tra để hiệu chỉnh ước lượng C1 và tính cả chi phí QR khi theo dõi D.

## Env và đầu ra

Mọi phiên đặt `JOB=c_train` và `NGPU=2`. Đặt `SMOKE=1` cho phiên kiểm tra, `SMOKE=0` cho tất cả phiên còn lại. Chép nguyên giá trị `RUNS` của phiên từ bảng. Mục đầu đi GPU 0 và mục thứ hai đi GPU 1. Chạy với giá trị mặc định của các env còn lại.

Mỗi tên trong `RUNS` có thư mục và log tương ứng dưới `/kaggle/working/c_train/`. Gói trong bảng chứa checkpoint BERT và tokenizer, `summary.json`, `train_log.jsonl`, log tiến trình và `stsb_embeddings.npz` với hai ma trận embedding fp16 có nhãn phân chia dev/test. `summary.json` có bảy điểm STS, trung bình và sai số làm trắng ở bước cuối khi có SGW. Sau phiên kiểm tra, xác minh hai gói có đủ các mục này và log có bước 30, 60.

| Phiên | RUNS | Gói kết quả |
|---|---|---|
| Kiểm tra | `probe_simcse=--method simcse --seed 1;probe_wcse=--method wcse --bert-passes 1 --perm per_view --num-groups 128 --m 3 --seed 1` | `probe_simcse-smoke.tar.gz`, `probe_wcse-smoke.tar.gz` |
| C1 seed 1 | `simcse_s1=--method simcse --seed 1;wcse_s1=--method wcse --bert-passes 1 --perm per_view --num-groups 128 --m 3 --seed 1` | `simcse_s1.tar.gz`, `wcse_s1.tar.gz` |
| C1 seed 2 | `simcse_s2=--method simcse --seed 2;wcse_s2=--method wcse --bert-passes 1 --perm per_view --num-groups 128 --m 3 --seed 2` | `simcse_s2.tar.gz`, `wcse_s2.tar.gz` |
| C1 seed 3 | `simcse_s3=--method simcse --seed 3;wcse_s3=--method wcse --bert-passes 1 --perm per_view --num-groups 128 --m 3 --seed 3` | `simcse_s3.tar.gz`, `wcse_s3.tar.gz` |

### C2

Mỗi phiên dùng 100.000 dòng đầu và hai seed 1, 2. So sánh với hàng đối chứng, riêng hàng bỏ SGW dùng hàng nhiều lượt BERT làm đối chứng để giữ nguyên số lượt và số mẫu dương.

| Phiên | RUNS | Gói kết quả |
|---|---|---|
| Đối chứng | `c2_base_s1=--method wcse --max-train-lines 100000 --seed 1;c2_base_s2=--method wcse --max-train-lines 100000 --seed 2` | `c2_base_s1.tar.gz`, `c2_base_s2.tar.gz` |
| Nhiều lượt BERT | `c2_passes_s1=--method wcse --bert-passes m+1 --max-train-lines 100000 --seed 1;c2_passes_s2=--method wcse --bert-passes m+1 --max-train-lines 100000 --seed 2` | `c2_passes_s1.tar.gz`, `c2_passes_s2.tar.gz` |
| Bỏ SGW | `c2_nosgw_s1=--method wcse_nosgw --max-train-lines 100000 --seed 1;c2_nosgw_s2=--method wcse_nosgw --max-train-lines 100000 --seed 2` | `c2_nosgw_s1.tar.gz`, `c2_nosgw_s2.tar.gz` |
| Hoán vị chung | `c2_shared_s1=--method wcse --perm shared --max-train-lines 100000 --seed 1;c2_shared_s2=--method wcse --perm shared --max-train-lines 100000 --seed 2` | `c2_shared_s1.tar.gz`, `c2_shared_s2.tar.gz` |
| Bỏ hoán vị | `c2_none_s1=--method wcse --perm none --max-train-lines 100000 --seed 1;c2_none_s2=--method wcse --perm none --max-train-lines 100000 --seed 2` | `c2_none_s1.tar.gz`, `c2_none_s2.tar.gz` |
| 32 nhóm | `c2_g32_s1=--method wcse --num-groups 32 --max-train-lines 100000 --seed 1;c2_g32_s2=--method wcse --num-groups 32 --max-train-lines 100000 --seed 2` | `c2_g32_s1.tar.gz`, `c2_g32_s2.tar.gz` |
| 384 nhóm | `c2_g384_s1=--method wcse --num-groups 384 --max-train-lines 100000 --seed 1;c2_g384_s2=--method wcse --num-groups 384 --max-train-lines 100000 --seed 2` | `c2_g384_s1.tar.gz`, `c2_g384_s2.tar.gz` |
| Hai mẫu dương | `c2_m2_s1=--method wcse --m 2 --max-train-lines 100000 --seed 1;c2_m2_s2=--method wcse --m 2 --max-train-lines 100000 --seed 2` | `c2_m2_s1.tar.gz`, `c2_m2_s2.tar.gz` |
| Bốn mẫu dương | `c2_m4_s1=--method wcse --m 4 --max-train-lines 100000 --seed 1;c2_m4_s2=--method wcse --m 4 --max-train-lines 100000 --seed 2` | `c2_m4_s1.tar.gz`, `c2_m4_s2.tar.gz` |
| Gradient qua W | `c2_grad_s1=--method wcse --no-stop-grad-w --max-train-lines 100000 --seed 1;c2_grad_s2=--method wcse --no-stop-grad-w --max-train-lines 100000 --seed 2` | `c2_grad_s1.tar.gz`, `c2_grad_s2.tar.gz` |

### D

So sánh với `wcse_s1` ở C1. Cả ba lượt dùng 1M câu và seed 1.

| Phiên | RUNS | Gói kết quả |
|---|---|---|
| D riêng lẻ | `d2_ns_s1=--method wcse --whiten ns --seed 1;d1_orth_s1=--method wcse --rotation orth --seed 1` | `d2_ns_s1.tar.gz`, `d1_orth_s1.tar.gz` |
| D kết hợp | `d_both_s1=--method wcse --whiten ns --rotation orth --seed 1` | `d_both_s1.tar.gz` |
