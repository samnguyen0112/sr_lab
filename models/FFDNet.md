# FFDNet RGB ×1 · nguồn gốc, cách chạy và tái tạo

Đây là mạng khử nhiễu **cùng kích thước** đã huấn luyện sẵn, không phải mạng phóng ảnh. Mạng không được huấn luyện lại bằng ảnh của người dùng. Suy luận diễn ra trên máy bạn bằng OpenVINO (GPU Intel hoặc CPU); ứng dụng không tải mô hình khi chạy, không cần cài PyTorch, ONNX hoặc ONNX Runtime. Tệp ONNX không chứa ảnh mẫu hay dữ liệu người dùng.

## Nguồn gốc

- K. Zhang, W. Zuo và L. Zhang, [FFDNet: Toward a Fast and Flexible Solution for CNN Based Image Denoising](https://arxiv.org/abs/1710.04026), IEEE Transactions on Image Processing, 2018.
- [Mô hình được phát hành bởi tác giả trong KAIR v1.0](https://github.com/cszn/KAIR/releases/tag/v1.0), tệp [ffdnet_color.pth](https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_color.pth), bản màu, không phải biến thể `_clip`. Tệp nguồn chỉ cần cho bước xuất lại mô hình.
- [Kiến trúc gốc](https://github.com/cszn/KAIR/blob/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e/models/network_ffdnet.py) và [cấu hình chạy màu](https://github.com/cszn/KAIR/blob/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e/main_test_ffdnet.py).
- [KAIR: giấy phép MIT](https://github.com/cszn/KAIR/blob/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e/LICENSE), Copyright (c) 2019 Kai Zhang. Bản sao đi kèm: [KAIR-MIT.txt](KAIR-MIT.txt). Không thấy điều khoản riêng cho trọng số trong bản phát hành v1.0. Giữ nguyên thông báo và giấy phép khi phân phối lại.
- Bản trong SR Lab: trích trọng số và bias từ checkpoint, chỉ chuyển 12 tầng tích chập và 11 ReLU sang ONNX, không huấn luyện hay lượng tử hóa lại. Việc sắp kênh và chuẩn hóa được thực hiện bằng NumPy trong [ffdnet.py](../srlab/image/ffdnet.py).

| Tệp | Byte | SHA-256 |
|---|---:|---|
| ffdnet_color.pth | 3.411.551 | `286f04f7e3a20254c067ba95efb5d3339f4fc8a09a365a93cd469184d4cdb279` |
| ffdnet_rgb_core.onnx | 3.410.891 | `87969ecbc26f43b11f06e98b0a4e4701d5bfbbdef9427044ff2cb6ea2662ea99` |

## Hoạt động

Với ảnh RGB 8-bit, sao chép biên phải/dưới nếu kích thước lẻ. Mỗi khối 2×2 được sắp thành 12 kênh theo thứ tự (màu, pha hàng, pha cột). Thao tác này có nghịch đảo chính xác, không nội suy hay bỏ pixel. Nối bản đồ nhiễu σ làm kênh thứ 13 và chia tất cả cho 255. Mạng dự đoán **ảnh sạch** với 12 kênh, không phải phần nhiễu cần trừ. Sắp lại đúng vị trí ban đầu, bỏ phần đệm, làm tròn và giới hạn trong [0, 255]. Không thay đổi chiều rộng, chiều cao hay tỉ lệ ảnh.

- Mỗi lớp dùng nhân 3×3, đệm 1; 96 kênh ẩn. Mỗi ô xử lý 320×320 px kèm ngữ cảnh biên rộng 24 px mỗi phía: 12 lớp × 1 gói × 2 px. Gốc ô chẵn để giữ pha. Ghép phần lõi, không trộn chồng vùng biên.
- Mức 0 trả về bản sao chính xác. Với mức chuẩn hóa t từ 0 tới 1, σ = 30 × t (t = 0,55 tương ứng 16,5/255). Khi σ < 3, trộn tuyến tính với ảnh đầu vào theo trọng số σ/3 để tránh biến đổi đột ngột ở gần 0. Cạnh ngắn dưới 3 px: giữ nguyên.
- σ là **giả thiết**, không tự đo nhiễu của ảnh. Với ảnh tương đối sạch, dùng mức nhỏ để tránh làm bệt vân da, lá hoặc tóc. Không coi mạng này là bộ sửa rung, giải nén JPEG, khôi phục chữ mất hay tái tạo chi tiết có thật.

## Tái tạo (tùy chọn, không dùng để chạy giao diện)

Tải tệp nguồn từ liên kết trên rồi chạy các lệnh sau trong thư mục này, trong môi trường ảo riêng cho bước chuyển đổi (đã thử với Python 3.12). Không cần đưa tệp .pth hoặc môi trường chuyển đổi vào ứng dụng.

```
python -m pip install numpy==2.5.5 onnx==1.18.0 protobuf==5.29.5 typing-extensions==4.14.1
python convert_ffdnet.py ffdnet_color.pth --output rebuilt.onnx
```

So sánh SHA-256 in ra với bảng trên. Script kiểm tra SHA-256 trước khi đọc, dùng `pickletools.genops` để duyệt thông tin ánh xạ trong tệp cố định, **không thực hiện unpickle**. Sau đó xác thực đồ thị bằng ONNX checker. Khi khởi tạo mạng, SR Lab kiểm tra lại SHA-256 trước khi nạp ONNX vào OpenCV.

## Kiểm thử

Từ thư mục chính: `python -m unittest discover -s tests -p test_ffdnet.py -v`. Có kiểm tra mức 0, ảnh lẻ, tính đảo của bước sắp kênh, chặn tệp sai SHA, giảm nhiễu tổng hợp và so sánh chạy theo ô với chạy toàn khung. Sai khác làm tròn dấu phẩy động được phép tối đa 1 mức 8-bit. Khi đóng gói, đồ thị tái tạo trùng từng byte. Kiểm tra độc lập lõi tích chập trên tensor thử 13×17×19 giữa NumPy và OpenCV 4.14.0 cho sai số tuyệt đối tối đa khoảng 5,91 × 10⁻⁶; đây không phải phép so sánh chất lượng với ảnh thật.

