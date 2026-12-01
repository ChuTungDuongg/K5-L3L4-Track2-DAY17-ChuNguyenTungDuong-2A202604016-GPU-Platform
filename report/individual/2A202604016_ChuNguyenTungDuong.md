# Báo cáo cá nhân Lab 17 · Từ một GPU đến một cụm worker

> Học viên thực hiện bài lab với sự hỗ trợ của Codex. Mục 6 ghi rõ phần hỗ trợ và nguồn số liệu.

## 1. Thông tin học viên

| Mục | Thông tin |
|---|---|
| Họ và tên | Chu Nguyễn Tùng Dương |
| MSSV | 2A202604016 |
| Lớp, email và ngày học theo lịch lớp | Chưa có thông tin xác nhận |
| Môi trường | Windows 11, Python 3.12.13, PyTorch `2.7.1+cu118`, GPU NVIDIA GeForce RTX 3050 Laptop 4 GB |
| Nguồn S1 | Kết quả benchmark trên GPU của máy thực hành |

[Repo bài lab](https://github.com/ChuTungDuongg/K5-L3L4-Track2-DAY17-ChuNguyenTungDuong-2A202604016-GPU-Platform) · [Kiểm tra GPU](../../results/env.json) · [Kiểm tra môi trường S2](../../results/local.json).

## 2. Tóm tắt cách làm

S1 đo tốc độ huấn luyện và suy luận ResNet-18 trên CIFAR-10. Sau phép đo gốc, các lượt thử thay từng yếu tố để quan sát ảnh hưởng đến tốc độ, độ trễ và độ khớp của dự đoán. S2 đo ba loại công việc bằng bốn cách chạy, kiểm tra chia dữ liệu qua các tiến trình và mô phỏng hai policy tăng giảm worker. S3 dùng các kết quả này để thiết kế dịch vụ phân loại ảnh kiện hàng cho 100 trạm giả định.

## 3. Kết quả và bằng chứng

### S1. Benchmark GPU

Lượt `baseline` đạt 1.687 ảnh/giây khi suy luận, với p95 7,05 ms mỗi batch. Lượt `workers2` giảm xuống 122 ảnh/giây và có thời gian khởi động 17,60 giây. Đây là ví dụ về chi phí khởi tạo worker khi tập dữ liệu suy luận nhỏ.

Kết quả xuất từ `bf16-train-repeat` đạt 4.753 ảnh/giây, tăng 181,8% so với lượt gốc. p95 là 9,79 ms mỗi batch 64 ảnh và thời gian khởi động là 0,256 giây. `agreement` đạt 100,00% khi đối chiếu nhãn dự đoán với bản FP32 tham chiếu dùng cùng trọng số.

[STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [Baseline](../../results/s1/bench_baseline.json) · [Profile](../../results/s1/profile_baseline_summary.json) · [batch64-losslog](../../results/s1/bench_batch64-losslog.json), [bf16-train-repeat](../../results/s1/bench_bf16-train-repeat.json), [bf16-train](../../results/s1/bench_bf16-train.json), [fp16-batch-preprocess](../../results/s1/bench_fp16-batch-preprocess.json), [fp16-batch64](../../results/s1/bench_fp16-batch64.json), [fp16-batched-loss](../../results/s1/bench_fp16-batched-loss.json), [fp16-channelslast](../../results/s1/bench_fp16-channelslast.json), [fp16-fused-sgd](../../results/s1/bench_fp16-fused-sgd.json), [fp16-train-batch128](../../results/s1/bench_fp16-train-batch128.json), [fp16-train-batch32](../../results/s1/bench_fp16-train-batch32.json), [fp16-train-batch64](../../results/s1/bench_fp16-train-batch64.json), [infer-batch64](../../results/s1/bench_infer-batch64.json), [workers2](../../results/s1/bench_workers2.json) · [Kết quả xuất S1](../../results/s1.json).

### S2. Chạy song song, chia kiện và autoscale

Matrix đủ 12 ô. W1 chạy nhanh nhất với processes ở 2,02× so với tuần tự. W2 và W3 đạt tốc độ cao nhất với threads trong lượt đo này, lần lượt là 7,24× và 8,52×. Phép đo riêng của W1 cho hệ số Amdahl hiệu dụng `s ≈ 0,154`. Tăng từ 4 lên 8 tiến trình chỉ tiết kiệm khoảng 44 ms trong lượt đo đó.

Phép chia kiện xử lý đúng một lần cả 6.000 kiện, với độ lệch tải 1,03×. Trên cùng trace mô phỏng, policy hàng đợi giảm thời gian chờ p95 từ 131 xuống 1 giây. Nó sử dụng 335 worker-giây so với 213 worker-giây của policy CPU. Chi phí mô phỏng giảm từ 20.897,0 xuống 335,0 do phần phạt chờ quá SLO giảm.

[Dự đoán ban đầu](../../submission/s2/predictions.yaml) · [Commit dự đoán `2258c49`](https://github.com/ChuTungDuongg/K5-L3L4-Track2-DAY17-ChuNguyenTungDuong-2A202604016-GPU-Platform/commit/2258c49) · [Matrix](../../results/s2/matrix.json) · [Scaling W1](../../results/s2/scale_w1_processes.json) · [Chia kiện](../../results/s2/shard.json) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · [Kết quả xuất S2](../../results/s2.json).

### S3. Thiết kế dịch vụ phân loại ảnh kiện hàng

Thiết kế chọn ứng dụng LogiX-VN với tải đỉnh giả định 1.800 yêu cầu/giây và SLO p95 200 ms. Tầng CPU nhận và chuẩn bị ảnh, sau đó tầng GPU phân loại theo batch. Các phần trong thiết kế trình bày giả định tải, tính số replica, tín hiệu scale, cách xử lý sự cố và chi phí. Hệ thống Kubernetes là phương án thiết kế và chưa triển khai.

[Thiết kế và tám câu hỏi](../../submission/s3/DESIGN.md) · [Thông số thiết kế](../../submission/s3/design.yaml) · [gpu-autoscaling.yaml](../../submission/s3/manifests/gpu-autoscaling.yaml), [gpu-availability.yaml](../../submission/s3/manifests/gpu-availability.yaml), [gpu-deployment.yaml](../../submission/s3/manifests/gpu-deployment.yaml), [gpu-service.yaml](../../submission/s3/manifests/gpu-service.yaml).

## 4. Quyết định kỹ thuật

Nhờ dùng SHA-256 trên toàn bộ mã kiện, các tiến trình luôn gán cùng một mã về cùng một worker. Mã đầy đủ cũng giúp phân tán kiện của kho lớn. Với tác vụ chờ I/O, hàng đợi phản ánh số yêu cầu chưa xử lý ngay cả khi CPU thấp. Đó là cơ sở để chọn hàng đợi làm tín hiệu scale trong thiết kế S3.

Một số cần giải thích được khi vấn đáp là p95 chờ 1 giây của policy hàng đợi. Đây là phân vị thời gian yêu cầu nằm trong hàng đợi của mô phỏng CP4. Số này phụ thuộc vào trace, công suất xử lý mỗi worker và thời gian khởi động. S3 cần đo lại p95 đầu cuối trên hệ thống chạy thật.

## 5. Khó khăn và cách xử lý

Trên Windows, `spawn` khiến tiến trình con nạp lại module. Đặt đoạn tạo pool dưới điều kiện `__name__ == "__main__"` giúp chỉ tiến trình chính tạo pool. Để gửi việc sang các tiến trình con, bộ chạy gọi trực tiếp hàm có thể nạp từ module và truyền từng đối số. Phần async giới hạn số yêu cầu đang xử lý đồng thời và trả kết quả theo thứ tự đầu vào.

## 6. Tự đánh giá và phạm vi hỗ trợ

CP1 có kiểm tra môi trường và mã học viên. CP2 có baseline, profile, 13 lượt thử hợp lệ và kết quả xuất. CP3 có matrix và đường scaling. CP4 có phép chia kiện đúng, hai lượt mô phỏng cùng điều kiện và kết quả xuất S2. CP5 có thiết kế, YAML và 4 tệp manifest. Kết quả từ `grade` là ước tính phần chấm công khai. Môi trường Kubernetes và chất lượng phân loại ảnh kiện thật vẫn cần kiểm thử.

Học viên chạy hai lượt S1 đầu tiên và các phép đo S2 ban đầu trong PowerShell. Codex hỗ trợ chuẩn bị môi trường, sửa mã, đề xuất dự đoán S2, chạy các lượt đo bổ sung và biên tập tài liệu. Khi đổi cấu hình S1 được chọn, hai mô phỏng autoscale được chạy lại bằng CLI của lab với cùng thời gian khởi động mới. [Quy định của lab](../../RULES.md).

## 7. Tài liệu tham khảo

- [Tài liệu Lab 17 và các checkpoint](../../CHECKPOINTS.md).
- [Hướng dẫn benchmark GPU](../../docs/s1-gpu.md), [hướng dẫn cụm worker](../../docs/s2-cluster.md) và [hướng dẫn thiết kế](../../docs/s3-design.md).
- [CIFAR-10 và CIFAR-100, Đại học Toronto](https://www.cs.toronto.edu/~kriz/cifar.html).
