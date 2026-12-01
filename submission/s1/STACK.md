# S1 · Môi trường chạy GPU

## Chuỗi phần cứng đến framework

```text
NVIDIA GeForce RTX 3050 Laptop GPU · 4096 MiB · compute capability 8.6 (sm_86)
  → Driver NVIDIA 536.45 trên Windows 11
  → CUDA runtime 11.8 và cuDNN 9.1.0
  → PyTorch 2.7.1+cu118 trong Python 3.12.13
  → torchvision ResNet-18
```

GPU thực thi các phép tính. Driver kết nối ứng dụng với GPU. CUDA runtime cùng cuDNN cung cấp API và các phép toán cho PyTorch. Lệnh `python run.py check env` xác nhận PyTorch nhận CUDA và ghi thông tin vào [env.json](../../results/env.json). Phiên bản CUDA 11.8 là phiên bản PyTorch báo qua `torch.version.cuda`.

## Hai tình huống không tương thích

1. Khi driver thấp hơn mức mà CUDA runtime trong wheel đòi hỏi, PyTorch có thể báo `CUDA driver version is insufficient for CUDA runtime version` khi khởi tạo GPU. Lỗi nằm ở tầng **driver ↔ CUDA runtime**. Cách xử lý là nâng driver lên mức tương thích hoặc chọn wheel có runtime phù hợp với driver hiện có. CUDA có cơ chế tương thích giữa một số phiên bản nhỏ cùng dòng, nên kiểm tra mức driver tối thiểu trước khi kết luận. [Tài liệu tương thích CUDA của NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
2. Nếu image chỉ chứa kernel đã biên dịch cho `sm_90` (Hopper), RTX 3050 `sm_86` (Ampere) không có mã GPU thích hợp để chạy. Khi gọi kernel có thể gặp lỗi `no kernel image is available for execution on the device`. Cần bản build có mã cho `sm_86` hoặc PTX nhắm đến kiến trúc phù hợp mà driver có thể biên dịch cho GPU này. [Hướng dẫn tương thích kiến trúc Ampere của NVIDIA](https://docs.nvidia.com/cuda/ampere-compatibility-guide/index.html)

Phần giải thích được biên tập với hỗ trợ AI. Thông số thiết bị lấy từ kết quả kiểm tra môi trường của bài lab.
