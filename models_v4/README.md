# Phục hồi AI ×1 · nhánh Real-ESRGAN cùng lưới

Mô-đun này dùng lõi CNN đã huấn luyện, không phải một kiểu resize. **Chiều cao, chiều rộng và lưới pixel luôn giữ nguyên.** Đây là bản chuyển đầu ra ×1 do SR Lab triển khai, không phải model ×1 do tác giả công bố và không tương đương chế độ Real-ESRGAN ×4. Không dùng nhận diện hay tái tạo riêng khuôn mặt. Chạy trên máy bạn bằng OpenVINO (GPU Intel hoặc CPU), không tải file từ mạng khi sử dụng; không gửi ảnh ra ngoài.

## Nguồn và giấy phép

- [Real-ESRGAN, Wang et al.](https://arxiv.org/abs/2107.10833): huấn luyện với các chuỗi suy giảm giả lập nhiều bước để phục hồi dữ liệu khó xác định kiểu suy giảm.
- Checkpoint nguồn: [`realesr-general-x4v3.pth` (bản phát hành chính thức v0.2.5.0)](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth). Cấu hình RGB 3 kênh, 64 đặc trưng, 32 khối thân, PReLU theo kênh: [mã triển khai và danh mục model](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md).
- [Mã kiến trúc SRVGGNetCompact](https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/archs/srvgg_arch.py): lõi xử lý ở lưới đầu vào, rồi mới tách 16 pha thành ảnh ×4. Chương trình này **không thực hiện bước tách pha hoặc nhánh phóng ảnh nearest**.
- [Giấy phép BSD 3-Clause ở kho tác giả](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) đi kèm bản phân phối v0.2.5.0; không thấy điều khoản riêng cho trọng số. Bản sao [RealESRGAN-LICENSE.txt](RealESRGAN-LICENSE.txt), kèm thông báo bản quyền. Giữ nguyên ghi chú này khi phân phối lại.

| File | Kích thước | SHA-256 |
|---|---:|---|
| Checkpoint chính thức | 4.885.111 byte | `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292` |
| Graph native trong bản ZIP | 4.756.642 byte | `badf859daf640da8629da02827742a95b05f2002dd0238cba1edf65ca4474ed3` |

## Gộp pha ở lưới ảnh đầu vào

Giữ nguyên toàn bộ các tầng đã huấn luyện, trừ đầu ra tích chập cuối. Ký hiệu trọng số và bias của 16 pha cho kênh màu c là W[c,p], b[c,p]. Chuyển đầu ra 48 kênh thành 3 kênh bằng cách lấy trung bình W và b trên chỉ số p **ngay khi xuất graph**, không chuyển ảnh đầu vào sang kích thước khác:

```text
W_native[c] = mean_p W[c,p]; b_native[c] = mean_p b[c,p]
delta = Conv(features, W_native, b_native)
restored = input + delta
```

Tích chập tuyến tính theo trọng số và bias, vì vậy phép gộp chính xác về đại số như tính các pha ẩn rồi lấy trung bình ở mỗi điểm đầu vào trước khi clip. Kiểm tra với chính checkpoint gốc: trên tensor thử 3×37×55, OpenCV cho sai khác tuyệt đối tối đa **2,92 × 10⁻⁶** so với cách tính đầy đủ 48 kênh rồi trung bình, trên thang [0,1]. Không có tensor độ phân giải cao trong graph phát hành. Không thể suy ra từ kiểm tra này rằng các chi tiết ảnh đã mất được khôi phục đúng.

Ở thời gian chạy, SR Lab dùng các ô 320 px với biên ngữ cảnh 34 px (bán kính 34 tích chập 3×3), phản chiếu biên thật, cắt đúng lõi từng ô rồi ghép. Không nội suy. Độ mạnh nhân vào phần dư giới hạn; ngăn thay đổi màu quá lớn bằng cách giới hạn phần dư màu quanh luma. Độ mạnh 0 trả bản sao chính xác.

## Khi nào nên dùng

Phù hợp hơn với **ảnh mờ nhẹ kèm nén JPEG hoặc nhiễu**, không thay thế nhánh khử rung PSF nếu biết hướng rung. Để ở mức vừa phải và kiểm tra từ ảnh gốc: ảnh vốn sạch có thể mất chi tiết và nhòe mạnh chỉ có thể cải thiện hạn chế. Không tự đưa chế độ học máy này vào ảnh sạch. Một kiểm tra nhanh trên crop ảnh phi hành gia 256×256, cùng lưới, có blur + nhiễu + nén JPEG, cho RGB PSNR **28,05 → 29,42 dB** ở độ mạnh 55%. Đây là một ảnh tham chiếu suy giảm giả lập, không phải cam kết trên ảnh thật. CPU chậm trên ảnh lớn, thử một vùng nhỏ trước khi áp dụng toàn bộ.

Mô hình chuyển động DeblurGAN-v2 MobileNet cũng được thẩm định nhưng **không** đưa vào ZIP: graph xuất được và chạy bằng ONNX Runtime, nhưng làm giảm PSNR ở một số mức rung giả lập trong thử nghiệm hiện tại. Không có kết luận rằng kết quả này phủ định điểm GoPro chính thức của tác giả; bộ mô phỏng và ảnh thử khác nhau.

## Tái tạo file (tùy chọn)

Không cài thêm gì để **chạy** mô-đun ngoài yêu cầu của app. Khi muốn **xuất lại** từ file chính thức, chạy trong môi trường ảo riêng, trong thư mục này:

```text
python -m pip install numpy==2.5.5 onnx==1.18.0 protobuf==5.29.5 typing-extensions==4.14.1
python convert_realesr.py realesr-general-x4v3.pth --output rebuilt.onnx
```

Trình xuất yêu cầu đúng SHA nguồn trước khi phân tích checkpoint, chặn mọi global ngoại trừ các trình dựng cấu trúc/tensor đã cho phép. Không dùng `torch.load`, không thực thi lớp từ checkpoint. Graph xuất được bằng cấu hình trên giống từng byte với file phân phối. Ứng dụng kiểm tra lại SHA-256 graph trước khi đưa vào OpenCV.

Kiểm thử từ thư mục app: `python -m unittest discover -s tests -p test_learned.py -v`.

# Phóng ×2/×4 · đủ 16 pha

`realesrgan-x4v3-phases.onnx` dùng cùng checkpoint, cùng giấy phép BSD 3-Clause như trên, nhưng giữ nguyên lớp cuối 48 kênh thay vì gộp pha. `superres.py` thực hiện PixelShuffle và cộng ảnh phóng nearest.

| File | Kích thước | SHA-256 |
|---|---:|---|
| realesrgan-x4v3-phases.onnx | 4.860.448 byte | `8b0aeecc789485dfd3b1f41ab0534d867ff666c9dbb82b53e78a43e42233544f` |
| realesrgan-wdn-x4v3-phases.onnx | 4.860.448 byte | `4640daf960d3a95c47548366541f75c4db33b11f71352bc0399b0bc477a6019e` |

File thứ hai chuyển từ checkpoint [`realesr-general-wdn-x4v3.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth) (4.885.111 byte, SHA-256 `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca`), cùng bản phát hành v0.2.5.0 và cùng giấy phép. Hai file có cùng kiến trúc, chỉ khác trọng số: bản này khử nhiễu nhẹ. `engine.py` trộn trọng số của hai file theo thanh **Mức khử nhiễu của AI**. Phục hồi AI 1× cũng dùng hai file này khi thanh ở dưới 100%, rồi lấy trung bình 16 pha; ở 100% nó dùng graph native ở trên.

Tái tạo bằng cùng môi trường ở mục trên:

```text
python convert_realesr_x4.py realesr-general-x4v3.pth --output rebuilt-x4.onnx
python convert_realesr_x4.py realesr-general-wdn-x4v3.pth --wdn --output rebuilt-wdn-x4.onnx
```

# Khuôn mặt AI ×1 · YuNet và CodeFormer

Chế độ **Khuôn mặt AI** dùng hai mô hình: YuNet để dò hộp mặt cùng 5 điểm mốc, và CodeFormer (`w = 0,85`) để tái tạo chi tiết trên bản cắt 512 × 512 của riêng khuôn mặt rồi ghép lại bằng mặt nạ viền mềm. Điểm ảnh ngoài mặt nạ giữ nguyên từng giá trị. Chi tiết bên trong khuôn mặt là do AI đoán, không dùng để nhận dạng danh tính.

## Nguồn và giấy phép

- **CodeFormer (Zhou et al., NeurIPS 2022):** [kho chính thức sczhou/CodeFormer](https://github.com/sczhou/CodeFormer), bản phát hành v0.1.0 [`codeformer.pth`](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) (376.637.898 byte, SHA-256 `1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7`). Giấy phép **S-Lab License 1.0** (chỉ dùng phi thương mại), bản sao [CodeFormer-LICENSE.txt](CodeFormer-LICENSE.txt). Vì tệp lớn hơn 100 MiB và có điều khoản phi thương mại, tệp ONNX sau khi xuất được đặt ở `models_local/codeformer.onnx` và không đưa vào git.
- **YuNet (Shiqi Yu / OpenCV Zoo):** [kho chính thức opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), bản `face_detection_yunet_2023mar.onnx`. Giấy phép **MIT**, bản sao [YuNet-MIT.txt](YuNet-MIT.txt).

| File | Vị trí | Kích thước | SHA-256 |
|---|---|---:|---|
| `codeformer.onnx` (tự cài cục bộ) | `models_local/` | 377.961.785 byte | `a5338ee812cbc4e4c2a031fd623041153d3c34eaa451b3f1a8ef89a8aaff23b3` |
| `face_detection_yunet_2023mar.onnx` | `models_v4/` | 232.589 byte | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `codeformer_check.png` | `models_v4/` | 685.040 byte | `3389b159f81ff8c3ae92984b54cac9fa0ea1049a4dc48a33b144d1e55c5354f1` |

`codeformer_check.png` (1024 × 512) đặt mặt phi hành gia NASA đã căn 512 × 512 ở nửa trái và kết quả OpenVINO CPU `f32` ở `w = 0,85` ở nửa phải, để `face.py` kiểm tra kết quả GPU `f32` (lệch tối đa 3 mức xám) mà không cần giữ thêm bản CPU trong RAM.

## Cài tệp `models_local/codeformer.onnx`

Khi thiếu `models_local/codeformer.onnx`, các chế độ khác của SR Lab vẫn chạy bình thường; riêng **Khuôn mặt AI** sẽ dò mặt trước và chỉ báo hướng dẫn cài đặt khi ảnh có khuôn mặt phù hợp.

Để tự xuất tệp từ trọng số chính thức (chạy trong một môi trường ảo riêng **ngoài** thư mục SR Lab, không thêm PyTorch vào SR Lab):

1. Tải `codeformer.pth` (v0.1.0), `basicsr/archs/vqgan_arch.py` và `basicsr/archs/codeformer_arch.py` từ kho chính thức `sczhou/CodeFormer` vào một thư mục tạm.
2. Trong môi trường ảo riêng, cài `torch` (bản CPU là đủ), `onnx` và `onnxscript`.
3. Chạy trình xuất kèm trong thư mục này (kiểm tra SHA-256 của checkpoint và nạp bằng `torch.load(..., weights_only=True)`):

```text
python convert_codeformer.py path/to/codeformer.pth --src path/to/archs --output ../models_local/codeformer.onnx
```

Kiểm tra tệp xuất ra khớp đúng SHA-256 trong bảng trên. SR Lab kiểm tra SHA-256 theo từng khối 1 MiB một lần mỗi lần mở tool rồi nạp trực tiếp từ đường dẫn.
