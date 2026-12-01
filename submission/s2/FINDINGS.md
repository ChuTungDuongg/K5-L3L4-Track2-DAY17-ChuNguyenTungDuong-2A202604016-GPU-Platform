# S2 · Kết quả CP3 và CP4

Số liệu lấy từ các phép đo trên máy Windows của người làm bài. AI hỗ trợ tổng hợp bảng, tính hệ số Amdahl và soạn phần diễn giải.

## Dự đoán và kết quả matrix

Matrix dùng 8 worker. Mỗi hệ số là thời gian chạy tuần tự chia cho thời gian của cách chạy tương ứng. Các số dự đoán lấy từ [predictions.yaml](predictions.yaml) và các số đo lấy từ [matrix.json](../../results/s2/matrix.json).

| Tác vụ | Cách chạy | Dự đoán | Đo được |
|---|---|---:|---:|
| W1 · Tính tuyến đường | Threads | 0,90× | 0,78× |
| W1 · Tính tuyến đường | Processes | 2,80× | 2,02× |
| W1 · Tính tuyến đường | Async | 1,00× | 0,90× |
| W2 · Băm SHA-256 | Threads | 4,00× | 7,24× |
| W2 · Băm SHA-256 | Processes | 2,80× | 3,05× |
| W2 · Băm SHA-256 | Async | 1,00× | 0,99× |
| W3 · Gọi server cục bộ | Threads | 7,00× | 8,52× |
| W3 · Gọi server cục bộ | Processes | 4,50× | 4,63× |
| W3 · Gọi server cục bộ | Async | 7,50× | 7,92× |

- **W1.** Processes nhanh nhất như dự đoán, với mức tăng 2,02× so với dự đoán 2,80×. Chi phí mở tiến trình và giao việc có thể làm giảm lợi ích của việc chia phép tính ra nhiều lõi. Threads chỉ đạt 0,78× với mã Python thuần bị giới hạn bởi GIL. Ở chế độ async, từng hàm tính chạy đồng bộ nên kết quả cũng quanh mốc tuần tự.
- **W2.** Threads đạt 7,24×, cao hơn đáng kể so với dự đoán 4,00×. Hàm băm nhả GIL khi xử lý khối dữ liệu lớn, nên nhiều luồng có thể băm đồng thời trong thư viện C. Processes đạt 3,05×, gần với dự đoán 2,80×. Async đạt 0,99× vì phép băm trong coroutine vẫn chạy đồng bộ.
- **W3.** Threads và async đều xử lý được nhiều yêu cầu trong lúc chờ server. Dự đoán ban đầu xếp async nhanh nhất. Trong lượt đo, threads nhanh hơn async khoảng 64 ms và hai cách đạt lần lượt 8,52× và 7,92×. Processes đạt 4,63×, gần với dự đoán 4,50×. Bảng thời gian bao gồm chi phí khởi tạo tiến trình.

## Scaling W1 với processes

Bảng scaling lấy **1 tiến trình** làm mốc. Số giây gốc nằm trong [scale_w1_processes.json](../../results/s2/scale_w1_processes.json).

| Số tiến trình | Thời gian | Tốc độ so với 1 tiến trình | Hiệu suất |
|---:|---:|---:|---:|
| 1 | 2,693 s | 1,00× | 100% |
| 2 | 1,337 s | 2,01× | 101% |
| 4 | 0,922 s | 2,92× | 73% |
| 8 | 0,877 s | 3,07× | 38% |

Khớp mô hình Amdahl theo thời gian chuẩn hóa `T(n) / T(1) = 1/n + s × (1 − 1/n)` bằng bình phương tối thiểu tại `n = 2, 4, 8` cho **`s ≈ 0,154`**. Mô hình ước tính khoảng 15,4% thời gian không giảm theo số tiến trình. Chi phí mở tiến trình và điều phối có thể góp vào phần này.

Tăng từ 4 lên 8 tiến trình chỉ tiết kiệm **44,3 ms**, khoảng **4,8%** thời gian ở mốc 4. Hiệu suất giảm từ 73% xuống 38%. Mốc 2 tiến trình đạt khoảng 100,7%, làm tròn lên 101%. Cần các lượt đo lặp để biết chênh lệch nhỏ này có ổn định không.

## Autoscale theo CPU và hàng đợi

Hai policy xử lý cùng 1.681 yêu cầu trên trace 1206. Cả hai lượt dùng thời gian khởi động 0,273 giây lấy từ tag `infer-batch64` của S1. Số liệu chi tiết nằm trong [lượt CPU](../../results/s2/autoscale_cpu_sim.json) và [lượt hàng đợi](../../results/s2/autoscale_queue_sim.json).

| Chỉ số | Theo CPU | Theo hàng đợi |
|---|---:|---:|
| Chờ p95 (giây) | 131 | 1 |
| Yêu cầu chờ quá SLO 2 giây | 91,31% | 0,00% |
| Tổng thời gian cấp worker (worker-giây) | 213 | 335 |
| Hàng đợi dài nhất (yêu cầu) | 1.087 | 73 |
| Số worker sẵn sàng cao nhất | 1 | 8 |
| Chi phí mô phỏng | 20.897,0 | 335,0 |

Trong mô phỏng, một worker bận hết công suất chỉ dùng 15% CPU vì tác vụ dành phần lớn thời gian để chờ I/O. Ngưỡng của policy CPU là 60%, nên policy giữ một worker cả khi hàng đợi tăng. Policy hàng đợi dùng số yêu cầu đang chờ và tốc độ tăng của hàng đợi để dự kiến số worker cần có khi worker mới sẵn sàng. Khi hàng đợi trống đủ lâu, policy giảm số worker theo từng bước.

Trên trace này, policy hàng đợi dùng thêm 57,3% worker-giây. Thời gian chờ giảm đủ để chi phí mô phỏng thấp hơn 98,4%. Chi phí này bằng tổng worker-giây cộng 0,2 lần tổng phần thời gian chờ vượt quá 2 giây của từng yêu cầu. Khi thời gian khởi động tăng, worker mới cần nhiều thời gian hơn để xử lý hàng đợi và kết quả có thể thay đổi.
