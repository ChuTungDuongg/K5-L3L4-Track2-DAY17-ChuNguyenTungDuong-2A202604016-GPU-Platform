# S1 · Tối ưu pipeline GPU

## Mốc so sánh và cách đo

Pipeline chạy ResNet-18 trên RTX 3050 Laptop. Mỗi lượt huấn luyện một epoch với 10.000 ảnh rồi đo lượt suy luận trên 2.000 ảnh. [Profile baseline](../../results/s1/profile_baseline_summary.json) ghi trung vị **15,10 ms** chờ DataLoader và **53,00 ms** cho cả chuyển dữ liệu lên thiết bị lẫn tính toán. Phép đo này gộp hai công đoạn sau, nên chưa xác định được riêng phần chuyển dữ liệu chiếm bao nhiêu.

Throughput suy luận dùng toàn bộ vòng đo, gồm đọc batch, chuyển dữ liệu và lấy dự đoán. p95 trong bảng là thời gian chạy forward trên GPU theo batch. Cold start của benchmark tính từ dựng model, gán trọng số đã đọc vào RAM, chuẩn bị model và chạy xong batch đầu.

| Tag | Train (ảnh/s) | Suy luận (ảnh/s) | p95 (ms/batch) | Cold start (s) | Khớp FP32 |
|---|---:|---:|---:|---:|---:|
| [baseline](../../results/s1/bench_baseline.json) | 363,68 | 1.686,71 | 7,05 | 0,181 | 100% |
| [workers2](../../results/s1/bench_workers2.json) | 171,25 | 122,36 | 15,28 | 17,601 | 100% |
| [infer-batch64](../../results/s1/bench_infer-batch64.json) | 278,24 | 1.793,85 | 12,17 | 0,273 | 100% |
| [batch64-losslog](../../results/s1/bench_batch64-losslog.json) | 270,78 | 1.076,68 | 16,49 | 0,457 | 100% |
| [fp16-batch64](../../results/s1/bench_fp16-batch64.json) | 353,36 | 2.192,76 | 9,25 | 0,329 | 99,95% |
| [fp16-channelslast](../../results/s1/bench_fp16-channelslast.json) | 316,14 | 2.781,42 | 8,87 | 0,225 | 99,95% |
| [fp16-batch-preprocess](../../results/s1/bench_fp16-batch-preprocess.json) | 287,28 | 5.056,79 | 9,53 | 0,243 | 99,95% |
| [fp16-train-batch32](../../results/s1/bench_fp16-train-batch32.json) | 379,42 | 6.327,04 | 6,10 | 0,222 | 99,90% |
| [fp16-fused-sgd](../../results/s1/bench_fp16-fused-sgd.json) | 401,85 | 6.122,80 | 10,73 | 0,300 | 99,95% |
| [fp16-train-batch64](../../results/s1/bench_fp16-train-batch64.json) | 383,18 | 6.167,59 | 8,16 | 0,227 | 100,00% |
| [fp16-batched-loss](../../results/s1/bench_fp16-batched-loss.json) | 426,02 | 4.804,09 | 9,77 | 0,166 | 99,95% |
| [fp16-train-batch128](../../results/s1/bench_fp16-train-batch128.json) | 409,31 | 5.856,32 | 7,69 | 0,234 | 100,00% |
| [bf16-train](../../results/s1/bench_bf16-train.json) | 686,19 | 2.635,83 | 23,74 | 0,581 | 100,00% |
| [bf16-train-repeat](../../results/s1/bench_bf16-train-repeat.json) | 1.139,09 | 4.753,42 | 9,79 | 0,256 | 100,00% |

Tỷ lệ khớp so dự đoán của từng lượt với bản FP32 tham chiếu chạy trên cùng trọng số. Có 13 lượt thử chạy trên CUDA đạt ngưỡng khớp 98%. Loss trung bình ở 20% số bước cuối của các lượt này nằm trong khoảng 1,645 đến 1,856, với ngưỡng 2,123 tính từ baseline.

## Từng thay đổi

### `workers2` · Thêm hai tiến trình đọc dữ liệu

**Giả thuyết.** Profile cho thấy chuẩn bị batch chiếm một phần thời gian, nên thử để hai worker làm song song. So với baseline, thay đổi duy nhất là `NUM_WORKERS` từ 0 lên 2.

**Kết quả.** Tốc độ suy luận giảm từ 1.686,71 xuống 122,36 ảnh/s, cold start tăng từ 0,181 lên 17,601 giây. Trên Windows, DataLoader phải khởi tạo các tiến trình mới khi tạo iterator. Cấu hình gốc của DataLoader không giữ worker giữa các lượt, nên lượt suy luận có thể trả chi phí này nhiều lần. Đó là cách giải thích phù hợp với cold start và throughput. Riêng p95 được đo sau khi batch đã chuyển vào GPU, nên phép đo này chưa xác định nguyên nhân độ trễ forward cũng tăng. Thử nghiệm được giữ làm ví dụ cho một thay đổi chưa đem lại lợi ích.

### `infer-batch64` · Tăng batch suy luận

**Giả thuyết.** Mỗi batch phải chuyển dữ liệu, khởi chạy forward và đồng bộ. Gom nhiều ảnh hơn mỗi batch có thể giảm số lần lặp các bước đó. Lượt này dùng cấu hình baseline và chỉ tăng `INFER_BATCH` từ 16 lên 64, với `NUM_WORKERS = 0`.

**Kết quả.** Throughput suy luận tăng 6,4% lên 1.793,85 ảnh/s. p95 theo batch tăng từ 7,05 lên 12,17 ms và cold start tăng từ 0,181 lên 0,273 giây. Bước tính bao gồm nhiều ảnh hơn, nên hệ thống phục vụ cần cân nhắc cả thời gian chờ gom batch. Thông lượng train thấp hơn baseline dù cách huấn luyện giữ nguyên. Số đo một lần mỗi cấu hình chưa cho phép quy mức giảm đó cho batch suy luận.

### `batch64-losslog` · Gom các lần đọc loss

**Giả thuyết.** Lệnh `loss.item()` buộc chờ để CPU đọc một giá trị từ GPU ở từng bước. Từ cấu hình `infer-batch64`, thử gom loss đã tách khỏi đồ thị tính toán và đọc theo nhóm ở các mốc ghi log. Số loss và thứ tự ghi nhận vẫn giữ nguyên.

**Kết quả.** Thông lượng train giảm từ 278,24 xuống 270,78 ảnh/s, tương đương khoảng 2,7%. Thay đổi này chỉ nằm ở vòng train, trong khi kết quả suy luận cũng dao động từ 1.793,85 xuống 1.076,68 ảnh/s. Một lượt đo cho mỗi cấu hình chưa tách được ảnh hưởng của thao tác đọc loss khỏi biến động giữa các lần chạy. Cấu hình này chưa chứng minh có lợi nên được lưu trong lịch sử commit để đối chiếu.

### `fp16-batch64` · Dùng độ chính xác hỗn hợp trên CUDA

Phần chuyển dữ liệu và tính toán chiếm 53,00 ms trong profile gốc. Lượt này giữ kích thước batch, dùng autocast và GradScaler khi huấn luyện, đồng thời chuyển trọng số và đầu vào suy luận sang FP16.

Phép đo đạt 353,36 ảnh/s khi huấn luyện và 2.192,76 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,855. Tỷ lệ dự đoán khớp FP32 là 99,95%.

### `fp16-channelslast` · Đổi cách bố trí tensor

Lượt này giữ FP16 và dùng bố trí `channels_last` cho ảnh cùng trọng số tích chập. Đây là cách thử giảm số lần chuyển bố trí và tận dụng các kernel chọn cho dữ liệu dạng này.

Phép đo đạt 316,14 ảnh/s khi huấn luyện và 2.781,42 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,852. Tỷ lệ dự đoán khớp FP32 là 99,95%.

### `fp16-batch-preprocess` · Resize và chuẩn hóa theo batch

Profile gốc ghi 15,10 ms chờ dữ liệu mỗi bước. Lượt này nhận ảnh gốc từ Dataset, resize bilinear trên cả batch `uint8`, sau đó chuẩn hóa theo kênh bằng NumPy. Phép đối chiếu trên 128 ảnh kiểm thử xác nhận tensor và nhãn khớp cách cũ.

Phép đo đạt 287,28 ảnh/s khi huấn luyện và 5.056,79 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,852. Tỷ lệ dự đoán khớp FP32 là 99,95%.

### `fp16-train-batch32` · Tăng batch huấn luyện lên 32

Huấn luyện vẫn lặp nhiều lần để gọi các phép tính GPU và cập nhật trọng số. Lượt này tăng batch huấn luyện lên 32 ảnh để giảm số lần cập nhật trong mỗi epoch. Batch suy luận giữ nguyên.

Phép đo đạt 379,42 ảnh/s khi huấn luyện và 6.327,04 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,778. Tỷ lệ dự đoán khớp FP32 là 99,90%.

### `fp16-fused-sgd` · Dùng fused SGD trên CUDA

Lượt này gom các phép cập nhật SGD vào kernel hợp nhất của PyTorch. Các hệ số học, momentum và weight decay giữ nguyên. Cách chạy CPU vẫn dùng SGD thông thường.

Phép đo đạt 401,85 ảnh/s khi huấn luyện và 6.122,80 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,645. Tỷ lệ dự đoán khớp FP32 là 99,95%.

### `fp16-train-batch64` · Tăng batch huấn luyện lên 64

Lượt này giảm thêm số bước cập nhật bằng batch huấn luyện 64 ảnh. Cần so loss cuối với ngưỡng của benchmark vì số lần cập nhật giảm.

Phép đo đạt 383,18 ảnh/s khi huấn luyện và 6.167,59 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,650. Tỷ lệ dự đoán khớp FP32 là 100,00%.

### `fp16-batched-loss` · Giảm đồng bộ trong vòng huấn luyện

Lượt này chuyển ảnh và nhãn bằng `non_blocking=True`, giữ loss tách khỏi đồ thị tính toán rồi gom các lần đọc về CPU. Các thay đổi giảm số lần CPU chờ GPU và vẫn trả về một giá trị loss cho mỗi batch.

Phép đo đạt 426,02 ảnh/s khi huấn luyện và 4.804,09 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,645. Tỷ lệ dự đoán khớp FP32 là 99,95%.

### `fp16-train-batch128` · Tăng batch huấn luyện lên 128

Lượt này tăng batch huấn luyện lên 128 ảnh để giảm số bước trong một epoch. Batch suy luận giữ nguyên và loss cuối tiếp tục được kiểm tra so với ngưỡng của benchmark.

Phép đo đạt 409,31 ảnh/s khi huấn luyện và 5.856,32 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,746. Tỷ lệ dự đoán khớp FP32 là 100,00%.

### `bf16-train` · Thử BF16 khi huấn luyện

Lượt này trở về batch huấn luyện 64 ảnh và chỉ đổi chế độ chính xác của phần huấn luyện. Trên thiết bị có BF16 phần cứng, autocast dùng BF16, còn GradScaler chỉ dùng với FP16. Suy luận vẫn dùng FP16.

Phép đo đạt 686,19 ảnh/s khi huấn luyện và 2.635,83 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,675. Tỷ lệ dự đoán khớp FP32 là 100,00%.

### `bf16-train-repeat` · Đo lặp cấu hình BF16

Giữ nguyên mã và cấu hình của `bf16-train`. Phép đo lặp kiểm tra thông lượng trên cùng thiết bị vì lượt trước có tốc độ suy luận thấp hơn các cấu hình dùng cùng cách suy luận.

Phép đo đạt 1.139,09 ảnh/s khi huấn luyện và 4.753,42 ảnh/s khi suy luận. Loss trung bình ở 20% số bước cuối là 1,675. Tỷ lệ dự đoán khớp FP32 là 100,00%.

## Cấu hình được chọn

Chọn **`bf16-train-repeat`** để xuất [kết quả S1](../../results/s1.json) vì lượt đo này vượt mục tiêu tự kiểm ở cả huấn luyện và suy luận. Lượt này suy luận 4.753,42 ảnh/s, bằng 2,82 lần baseline. p95 mỗi batch là 9,79 ms và thời gian khởi động là 0,256 giây. CP4 dùng thời gian khởi động này. S3 tính thêm thời gian xếp hàng và gom batch khi lập ngân sách độ trễ.

Lượt huấn luyện nhanh nhất là `bf16-train-repeat` với 1.139,09 ảnh/s, bằng 3,13 lần baseline. Giá trị này là thông lượng của một epoch có cùng số ảnh, với loss kiểm tra theo cửa sổ cuối của từng lượt.

Lượt suy luận nhanh nhất là `fp16-train-batch32` với 6.327,04 ảnh/s. Kết quả giữa các lần chạy có thể dao động, kể cả khi cùng mã suy luận. Vì vậy bảng giữ cả các lần đo lặp cùng tag cấu hình để đối chiếu.

Học viên thực hiện bài lab với sự hỗ trợ của Codex. Học viên chạy `baseline` và `workers2` ở PowerShell. Codex hỗ trợ các lượt đo bổ sung trên cùng GPU và biên tập phần diễn giải. Các tệp JSON là đầu ra của lệnh đo trong lab.
