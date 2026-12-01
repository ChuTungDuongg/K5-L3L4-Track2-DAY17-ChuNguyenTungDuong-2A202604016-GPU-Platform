# Mở rộng dịch vụ phân loại ảnh kiện hàng LogiX-VN

## 1. Ứng dụng và tải dự kiến

Dịch vụ nhận ảnh từ camera tại trạm phân loại, dự đoán tình trạng kiện hàng và trả nhãn để trạm quyết định hướng xử lý. Ảnh thiếu sáng, hỏng hoặc có kết quả dưới ngưỡng tin cậy sẽ đi vào luồng kiểm tra thủ công. Mục tiêu là mở rộng từ 1 lên 100 trạm.

Mỗi yêu cầu mang một ảnh đã cắt quanh kiện hàng. Trạm dự kiến nhận một trong ba nhãn gồm nguyên vẹn, móp và rách. Khi kết quả có độ tin cậy thấp, trạm chuyển kiện sang kiểm tra thủ công. Giả định một trạm gửi tối đa 18 ảnh/s khi băng chuyền hoạt động liên tục. Nếu 100 trạm cùng đạt mức này, tải đỉnh là **1.800 yêu cầu/s**. Kịch bản ngày làm việc gồm 4 giờ ở mức đỉnh và 20 giờ ở mức 180 yêu cầu/s cho toàn hệ thống. Trung bình là **450 yêu cầu/s**, nên tỷ lệ đỉnh trên trung bình là **4 lần**.

Mục tiêu p95 từ lúc cổng tiếp nhận ảnh đến lúc gửi quyết định là **200 ms**. Trạm cần kết quả trong thời gian đủ ngắn để điều phối kiện hàng. Nhật ký camera và tốc độ thực của băng chuyền sẽ là cơ sở điều chỉnh giả định tải và mục tiêu độ trễ.

## 2. Nút thắt và bằng chứng từ bài lab

<!-- evidence-start -->
Lượt GPU **bf16-train-repeat** trong S1 đạt **4.753,42 ảnh/s** với lô 64 ảnh. p95 của phép suy luận trên lô là 9,79 ms và thời gian khởi động là **0,256 giây**. Đây là phép đo ResNet-18 với CIFAR-10 trên RTX 3050 Laptop 4 GB, dùng làm mốc để ước lượng tầng GPU. Độ chính xác trên ảnh kiện hàng cần một tập đánh giá riêng. [Kết quả S1](../../results/s1.json)

Trong mô phỏng S2 trên cùng luồng tải và cùng thời gian khởi động, p95 chờ giảm từ **131 giây** với tín hiệu CPU xuống **1 giây** với tín hiệu hàng đợi. Kết quả này giải thích vì sao tầng suy luận cần theo dõi hàng đợi khi số việc chờ tăng. [Policy CPU](../../results/s2/autoscale_cpu_sim.json) · [Policy hàng đợi](../../results/s2/autoscale_queue_sim.json)
<!-- evidence-end -->

Giải mã ảnh, đổi kích thước và chuẩn hóa dữ liệu chủ yếu tốn CPU. Chờ hàng đợi và trả kết quả chủ yếu tốn thời gian I/O. GPU thực hiện suy luận theo lô. Mỗi lô có tối đa 64 ảnh và chạy sớm nếu ảnh đầu tiên đã chờ 10 ms, để tải thấp vẫn có phản hồi. Các chỉ số p95 từ S1 và S2 có phạm vi đo riêng. Mục tiêu 200 ms của ứng dụng cần một phép đo đầu cuối trên ảnh kiện hàng thực.

## 3. Tính số bản sao

Cả hai tầng nhận toàn bộ luồng ảnh. Với tải đỉnh `λ = 1.800 yêu cầu/s`, số bản sao bằng `ceil(λ / (X × ρ))`. `X` là tốc độ giả định của một bản sao và `ρ` là mức sử dụng mục tiêu. Định luật Little dùng `L = λ × W`, trong đó `W` là thời gian trung bình giả định tại một tầng.

| Tầng | X mỗi bản sao | ρ | Tối thiểu | Tại đỉnh | W | L tại đỉnh |
|---|---:|---:|---:|---:|---:|---:|
| API và tiền xử lý CPU | 300 yêu cầu/s | 70% | 3 | 9 | 20 ms | 36 yêu cầu |
| Suy luận GPU | 1.200 yêu cầu/s | 65% | 2 | 3 | 40 ms | 72 yêu cầu |

Tầng CPU cần `ceil(1.800 / 210) = 9` bản sao tại đỉnh và `ceil(450 / 210) = 3` theo tải trung bình. Công suất 300 yêu cầu/s mỗi bản sao là giả định phần cứng. Tầng GPU dùng mức thiết kế 1.200 ảnh/s mỗi card, thấp hơn tốc độ đo trong lab để dành khoảng trống cho lớp phục vụ. Với mức sử dụng mục tiêu 65%, mỗi bản sao đảm nhận 780 yêu cầu/s, nên cần `ceil(1.800 / 780) = 3` GPU khi đạt đỉnh. Hai GPU sẵn sàng ở mức tối thiểu giúp hệ thống tiếp tục phục vụ khi mất một pod ngoài giờ cao điểm.

Với thời gian khởi động giả định **1,5 giây** ở tầng CPU và **30 giây** ở tầng GPU, `λ × T_cold` lần lượt là **2.700** và **54.000** lượt đến ở tải đỉnh. Đây là số yêu cầu có thể đến trong lúc một bản sao mới khởi động. Nếu hai GPU hiện có phục vụ theo mục tiêu 780 yêu cầu/s mỗi card, lượng dồn thêm trong 30 giây ở tải đỉnh là `(1.800 − 2 × 780) × 30 = 7.200` yêu cầu. Ứng dụng phải tăng sẵn lên ba GPU trước giờ cao điểm để tránh tích hàng đợi vượt SLO. Nếu phép đo trên L4 chỉ đạt 900 ảnh/s mỗi GPU, giữ mục tiêu sử dụng 65% sẽ cần `ceil(1.800 / (900 × 0,65)) = 4` GPU. Trong trường hợp này cần nâng quota và bổ sung node. Trong khi chờ, cổng tiếp nhận giới hạn yêu cầu, báo thời gian thử lại và giữ khóa chống trùng.

## 4. Kiến trúc và tín hiệu tăng giảm bản sao

```mermaid
flowchart LR
    Camera["Camera tại trạm"] --> Ingest["Deployment CPU<br/>API, xác thực và tiền xử lý"]
    Ingest --> Queue["Hàng đợi inference<br/>kèm hạn xử lý"]
    Queue --> GPU["Deployment GPU<br/>ResNet-18 và gom lô ảnh"]
    GPU --> Result["Trả nhãn về trạm"]
    Ingest --> Manual["Luồng kiểm tra thủ công"]
    GPU --> Manual
    Queue --> Prom["Prometheus"]
    Prom --> Keda["KEDA"]
    Keda -.-> GPU
```

Tầng CPU tăng theo số yêu cầu đồng thời tại API. Tầng GPU tăng theo độ dài hàng đợi và tốc độ ảnh đi vào. KEDA dùng ngưỡng **32 ảnh chờ** và **780 yêu cầu/s** trên mỗi pod cho hai tín hiệu tương ứng. Tại các khung giờ có lịch, hệ thống vận hành đặt mức tối thiểu tạm thời là ba GPU trước đỉnh tải. Cấu hình hiện tại cần một lịch vận hành bên ngoài để cập nhật mức tối thiểu. Sau cao điểm, cửa sổ ổn định 120 giây giúp tránh giảm bản sao khi tải dao động.

Mỗi yêu cầu mang `request_id` và thời điểm hết hạn. Worker chỉ bắt đầu lấy việc sau khi nạp trọng số và chạy nóng thành công. Nếu một lượt thử lại trùng `request_id`, lớp tiếp nhận sử dụng kết quả đã ghi trong thời hạn lưu khóa. Trạm nhận trạng thái cần kiểm tra thủ công nếu ảnh kém chất lượng hoặc yêu cầu vượt thời hạn xử lý. [Tài liệu Prometheus scaler của KEDA](https://keda.sh/docs/2.18/scalers/prometheus/)

## 5. GPU và phân bổ tài nguyên

Cấu hình dự kiến dùng **2 GPU thường trực**, tăng lên **3 GPU** khi đạt đỉnh. Mỗi pod giữ riêng một **NVIDIA L4 24 GB**, dòng GPU máy chủ dành cho các tác vụ suy luận. RTX 3050 Laptop là card đã chạy benchmark của lab. Mức 1.200 ảnh/s là giả định để tính số bản sao, cần đo lại trên L4 với kích thước ảnh, kích thước lô và trọng số dự kiến. [Thông số NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/)

Giữ GPU riêng cho mỗi pod giúp hạn chế nhiễu về p95 giữa các tác vụ phân loại. Các pod nằm trên các node khác nhau và cụm ưu tiên trải chúng qua các vùng sẵn sàng. Namespace trực tuyến có quota ba GPU. Nếu có nhóm huấn luyện dùng chung cụm, chạy các batch job trên nhóm node khác và quản lý quota của job bằng Kueue. [Tài liệu cấp tài nguyên GPU của Kubernetes](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

## 6. Manifest của tầng GPU

| File | Cấu hình |
|---|---|
| [gpu-deployment.yaml](manifests/gpu-deployment.yaml) | Deployment, một GPU mỗi pod, giới hạn gom lô và probe. |
| [gpu-service.yaml](manifests/gpu-service.yaml) | Service nội bộ cho endpoint kiểm tra và giám sát tầng suy luận. |
| [gpu-autoscaling.yaml](manifests/gpu-autoscaling.yaml) | KEDA ScaledObject theo dõi hàng đợi và tốc độ yêu cầu, giữ 2 đến 3 pod. |
| [gpu-availability.yaml](manifests/gpu-availability.yaml) | PodDisruptionBudget cho các lần gián đoạn tự nguyện và quota ba GPU. |

Các manifest là cấu hình thiết kế. Để triển khai cần namespace `logix-vision`, ít nhất ba node L4 gắn nhãn `logix.vn/gpu-class=l4`, NVIDIA device plugin, KEDA và Prometheus có các chỉ số tương ứng. Registry mẫu phải được thay bằng registry thật chứa image đã đóng gói trọng số đúng phiên bản. Trọng số triển khai sẽ huấn luyện từ ảnh kiện hàng có nhãn của các trạm. Tập đánh giá cần tách theo trạm hoặc thời điểm để kiểm tra khả năng tổng quát trước khi phát hành. Cụm cũng cần hàng đợi, Secret `parcel-inference-queue` và API tiền xử lý. Hai chỉ số Prometheus cần giữ chuỗi thời gian ở giá trị 0 khi không có ảnh chờ để phân biệt với lúc exporter mất kết nối.

`/readyz` phải trả lỗi cho đến khi tiến trình nạp xong trọng số lên GPU và hoàn tất phép suy luận làm nóng. Worker chỉ bắt đầu lấy việc từ hàng đợi sau mốc này. `/livez` kiểm tra tiến trình còn hoạt động. Startup probe dành tối đa khoảng 120 giây để khởi tạo, còn readiness probe theo dõi trạng thái sẵn sàng sau đó. [Tài liệu probe của Kubernetes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)

## 7. Phát hiện và xử lý sự cố

| Tình huống | Dấu hiệu | Xử lý |
|---|---|---|
| Camera bẩn hoặc mất nét | Tỷ lệ ảnh nhòe và nhãn độ tin cậy thấp tăng theo camera. | Chuyển camera đó sang kiểm tra thủ công và yêu cầu vệ sinh tại trạm. |
| Nhiều trạm gửi dồn cùng lúc | Tuổi yêu cầu chờ lâu nhất tăng, p95 vượt 200 ms và số pod Ready thiếu so với mục tiêu. | Tăng sẵn bản sao theo lịch, ưu tiên lưu lượng của trạm đang vận hành và trả 429 cho phần vượt tải. |
| Pod mới thiếu trọng số hoặc sai phiên bản | `/readyz` báo lỗi, log cho thấy lỗi nạp hoặc sai phiên bản. | Dừng rollout, khôi phục image trước và giữ các pod đã sẵn sàng phục vụ. |
| Mất node đang chạy GPU | GPU exporter mất chỉ số và số pod Ready giảm. | Chuyển việc sang pod còn hoạt động. Nếu hàng đợi vượt hạn, giữ ảnh tại trạm hoặc đưa kiện sang luồng thủ công. |

## 8. Chi phí và phương án tiết kiệm

Đơn giá giả định là **0,35 USD/GPU-giờ**. Hai GPU chạy cả ngày dùng **48 GPU-giờ**. Nếu giữ ba GPU cả ngày, mức trần là **72 GPU-giờ**. Theo lịch 20 giờ chạy hai GPU và 4 giờ chạy ba GPU, tổng cộng dùng **52 GPU-giờ/ngày**, tương đương **18,20 USD/ngày** cho GPU. Ở mức trung bình 450 yêu cầu/s, hệ thống nhận **38,88 triệu yêu cầu/ngày**, nên phần GPU ước tính khoảng **0,00047 USD cho 1.000 yêu cầu**. Phép tính còn cần bổ sung CPU, lưu trữ, mạng và vận hành nếu dùng để lập ngân sách triển khai.

Nếu ngoài giờ cao điểm chỉ giữ một GPU, kịch bản 20 giờ chạy một GPU và 4 giờ chạy ba GPU dùng **32 GPU-giờ/ngày**, tương đương **11,20 USD/ngày**. Cách này tiết kiệm khoảng **38%** chi phí GPU, đồng thời tăng rủi ro gián đoạn vì ngoài cao điểm chỉ còn một pod sẵn sàng.

## Kết luận và giới hạn kiểm chứng

Thiết kế cơ sở dùng hai GPU thường trực và ba GPU theo lịch cao điểm. Kết quả S1 và S2 giúp chọn mức công suất ban đầu và tín hiệu theo dõi hàng đợi. Công suất dự kiến, độ trễ 200 ms và thời gian khởi động 30 giây vẫn là các giả định. Cần chạy thử với ảnh kiện thực tế và tải đồng thời từ nhiều trạm để kiểm tra các ngưỡng trước khi triển khai.
