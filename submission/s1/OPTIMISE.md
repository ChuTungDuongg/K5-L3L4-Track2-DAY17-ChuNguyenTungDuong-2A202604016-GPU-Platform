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

Tỷ lệ khớp so dự đoán của từng lượt với bản FP32 tham chiếu chạy trên cùng trọng số. Cả ba thử nghiệm đạt ngưỡng 98% và đều chạy trên CUDA. Trung bình loss ở 20% số bước cuối nằm trong khoảng 1,753–1,856, dưới giới hạn 1,15 lần giá trị baseline 1,846.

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

## Cấu hình được chọn

Chọn **`infer-batch64`** để xuất [kết quả S1](../../results/s1.json) vì đây là lượt có throughput suy luận cao nhất trong số các lượt hợp lệ đã đo. p95 theo batch ở mức 12,17 ms và cold start là 0,273 giây. CP4 dùng cold start này. Thiết kế S3 cần cộng thêm thời gian hàng đợi và gom batch khi ước lượng độ trễ người dùng.

Baseline và `workers2` do người học chạy. Hai lượt bổ sung được chạy bằng runner của lab trên chính GPU của người học, với Codex thao tác theo yêu cầu. Phần phân tích là bản soạn có hỗ trợ AI. Các tệp JSON do lệnh đo tạo ra.
