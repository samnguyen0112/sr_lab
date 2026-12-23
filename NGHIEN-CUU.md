# SR Lab v4 · Những gì bản nâng cấp thật sự làm

## 1. Ba việc khác nhau

**Phóng (resize)** tăng số điểm ảnh đầu ra. **Phục hồi** dự đoán lại giá trị tại các điểm ảnh đang có để giảm suy giảm do nén, nhiễu hoặc mờ. **Chỉnh ảnh** thay đổi tông, màu và tương phản vi mô mà không nhất thiết làm tăng độ trung thực so với một ảnh gốc sạch. Bản v4 có cả ba. Các chế độ 1× chỉ làm hai việc sau: chúng từ chối hệ số khác 1 và có kiểm thử cấm gọi hàm resize. Việc phóng ảnh nằm riêng trong `superres.py`, xem mục 5.

Một ảnh rất nhỏ không đủ thông tin để xác nhận lông mi, chữ hoặc kết cấu đã mất. Làm cạnh nhìn rõ hơn không đồng nghĩa khôi phục một chi tiết thật. Không coi đầu ra AI là bằng chứng đối với khuôn mặt, biển hoặc chữ quan trọng.

## 2. Các nhánh thuật toán và nền tảng

- **Phục hồi AI ở 1×:** dùng trọng số chính thức Real-ESRGAN general-x4v3 và **chuyển đầu ra của lớp cuối về hiệu chỉnh trên lưới 1×**. Mô hình gốc được huấn luyện cho ×4. Bản thích nghi lấy trung bình 16 nhánh hiệu chỉnh sub-pixel theo từng kênh ngay trong trọng số lớp tích chập cuối. Nhờ tính tuyến tính, trung bình các đáp ứng của lớp cuối bằng đáp ứng của trọng số trung bình (trước khi clip). Ứng dụng cộng hiệu chỉnh có điều tiết vào ảnh đầu vào; không dựng ảnh ×4, không resize về 1×. Đây là bản thích nghi, **không phải một mô hình mới được huấn luyện riêng cho phục hồi 1×**. [Mô hình gốc, trọng số và mã nguồn](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md).
- **Giảm nén AI:** DnCNN-3 trên độ chói, giữ thông tin màu sai khác của ảnh gốc; thích hợp khi JPEG làm mất chất lượng cạnh. [KAIR: JPEG deblocking bằng DnCNN-3](https://github.com/cszn/KAIR/blob/master/main_test_dncnn3_deblocking.py).
- **Khử nhiễu AI:** FFDNet màu; độ mạnh điều khiển mức nhiễu giả định. Phù hợp nhất với nhiễu tương tự dữ liệu huấn luyện, có thể làm mất vân thật trên ảnh khá sạch. [FFDNet](https://arxiv.org/abs/1710.04026) · [KAIR](https://github.com/cszn/KAIR).
- **Giữ thuật toán chuyên biệt:** Non-local Means cho nhiễu, phát hiện pha lưới JPEG để làm mềm ranh giới khối vừa phải, Wiener điều chuẩn cho mờ Gaussian/vệt chuyển động nếu đoán được kernel. Phục hồi kết hợp v3 dùng ba bước giảm lỗi với cường độ hạ bớt; không mặc định tốt nhất. [OpenCV Motion Deblur](https://docs.opencv.org/4.x/d1/dfd/tutorial_motion_deblur_filter.html).
- **Chân dung/Phong cảnh/Ảnh điện thoại:** áp dụng các lớp cơ sở giữ cạnh ở các mức khác nhau. Chân dung giảm tác động ở vùng màu gần da (không phải mask khuôn mặt chính xác), phong cảnh ưu tiên tương phản kết cấu có sẵn, điện thoại nâng tối và kiểm soát nhiễu tần số cao. Không đổi hình học mặt hay sinh thêm mắt/tóc. [He, Sun & Tang: Guided Image Filtering](https://people.csail.mit.edu/kaiming/eccv10/index.html).
- **Tăng chi tiết 1×:** dùng độ nhất quán hướng của cạnh để hạn chế tăng hạt đơn lẻ, chặn quầng sáng/tối bằng giới hạn lân cận. Không chạy dịch vụ bên ngoài.
- **Gợi ý tự động:** lấy vài crop native; đo dấu hiệu hạt trên vùng phẳng, độ mờ của cạnh (mục 6), vệt rung thẳng (mục 7), bước nhảy lặp chu kỳ 8, kiểm tra vùng giống khuôn mặt ở trung tâm. Số lượng khuôn mặt chỉ là dấu hiệu hướng dẫn bộ lọc, không nhận diện danh tính. Đây không phải bộ chẩn đoán loại mờ.

## 3. Cách đo

Đo PSNR/SSIM trên độ chói cùng số pixel và cùng khung. Tạo lỗi mô phỏng từ ảnh nguồn, đo lại so với ảnh sạch; luôn để hàng Trước xử lý. Bộ đánh giá bổ sung có ảnh NASA và hình chữ/đồ họa tổng hợp, các seed khác nhau, ảnh sạch và mẫu rung sai hướng. Báo mức tăng trung vị và trường hợp đi xuống. Ảnh thật không có ảnh gốc sắc đối chứng chỉ được so bằng mắt, không gán PSNR/SSIM giả. Chế độ màu/chân dung không bị xếp hạng bằng PSNR vì mục đích là thẩm mỹ.

Không chạy A/B với Topaz hay Remini trên cùng bộ ảnh, nên số liệu của v4 không đo khoảng cách với các dịch vụ đó. Dùng 1× và soi cùng tọa độ, nhất là chữ, mắt, tóc, mép mái nhà và vùng tối; dừng ở độ mạnh thấp nhất cho lợi ích nhìn thấy.

## 4. Kết quả bản v4 và các điểm thất bại

33 ca mô phỏng ở những kích thước từ 144 × 144 đến 192 × 160, gồm 3 mẫu cảnh/chi tiết và nhiều seed nhiễu. Không dùng kết quả từ một mẫu để thay thế toàn bộ bảng.

| Điều kiện | Kết quả trung vị so với ảnh lỗi |
|---|---|
| Mờ nhẹ kiểu ảnh điện thoại trong bộ mô phỏng | Real-ESRGAN thích nghi: **+2,39 dB PSNR**. |
| Nhiễu nhẹ + mờ + nén hỗn hợp | Real-ESRGAN thích nghi: **+1,60 dB PSNR**, **+0,047 SSIM**. |
| JPEG Q46 từ bộ mô phỏng | DnCNN-3: **+0,67 dB PSNR**, **+0,013 SSIM**. |
| Rung biết đúng hướng trong bộ mô phỏng | Khử mờ Wiener: **+2,19 dB**, tốt hơn Real-ESRGAN thích nghi (**+0,07 dB**) trong điều kiện này. |
| Ảnh đã sạch | Real-ESRGAN thích nghi giảm SSIM trung vị khoảng **0,010**; cả ba mẫu sạch đều kém đi theo tiêu chí thử. Vì vậy không chạy mô hình này mặc định cho ảnh sạch. |

Bộ lọc cổ điển dùng sai hướng rung có thể làm kém hơn cả đầu vào. DeblurGAN-v2 MobileNet cũng được thử nhưng không đưa vào bản phát hành: ở phép thử rung tổng hợp hiện tại nó giảm PSNR. Điều này không phủ nhận điểm trên tập huấn luyện hoặc bộ benchmark của tác giả; điều kiện và ảnh thử khác nhau. Tham khảo thực nghiệm: `examples/v4-evaluation.json`, gồm 8 phương pháp (+ ảnh lỗi làm mốc), 33 ca và 48 tóm tắt.

## 5. Super Resolution ×2/×4

**Kiến trúc.** Real-ESRGAN general-x4v3 (SRVGGNetCompact) có 34 lớp tích chập 3×3, 64 kênh, PReLU. Mọi lớp chạy trên lưới ảnh nhỏ; lớp cuối cho 48 kênh = 3 màu × 16 vị trí con. PixelShuffle xếp 16 vị trí đó thành ô 4×4 điểm ảnh mới, rồi cộng với ảnh nhỏ phóng nearest. Kết quả ×2 là trung bình từng ô 2×2 của lưới ×4. Đầu ra cuối: `bicubic + độ_mạnh × (AI − bicubic)`.

Bản 1× ở mục 2 lấy trung bình cả 16 vị trí nên bỏ phần thông tin tạo độ phân giải; bản này giữ lại đủ. File ONNX được đối chiếu với PyTorch dùng trọng số gốc: sai khác tuyệt đối tối đa 1,6 × 10⁻⁵ trên thang [0,1].

**Cách đo.** 5 ảnh của scikit-image không dùng khi phát triển (chelsea, coffee, rocket, motorcycle_left, page), cắt giữa tối đa 384 px, thu nhỏ bằng `superres_bench.shrink` rồi phóng lại. "Điện thoại" là mờ + thu nhỏ + nhiễu σ=3 + JPEG Q75. Số trong bảng là trung bình PSNR (dB) / SSIM trên kênh sáng.

| Phép thử | Bicubic | Lanczos | AI 50% | AI 100% |
|---|---|---|---|---|
| ×2, chỉ thu nhỏ | 28,92 / 0,886 | 29,20 / 0,893 | **30,00 / 0,914** | 28,02 / 0,895 |
| ×2, điện thoại | 26,87 / 0,797 | 26,96 / 0,799 | **28,01 / 0,846** | 26,73 / 0,840 |
| ×4, chỉ thu nhỏ | 25,15 / 0,731 | 25,25 / 0,734 | **25,42 / 0,761** | 24,03 / 0,745 |
| ×4, điện thoại | 23,99 / 0,661 | 24,00 / 0,662 | **24,39 / 0,699** | 23,31 / 0,692 |

**Đọc kết quả.** AI 100% nhìn nét nhất nhưng PSNR thấp hơn bicubic ở cả bốn phép thử. Đây là đánh đổi giữa độ trung thực và cảm nhận (perception–distortion trade-off): mạng huấn luyện kiểu GAN ưu tiên ảnh trông thật, còn PSNR phạt mọi chi tiết lệch vị trí. Trộn 50% cho PSNR và SSIM trung bình cao hơn bicubic ở cả bốn phép thử, dù từng ảnh vẫn có ca thua (ảnh trang chữ ×4).

**Giới hạn.** Chữ nhỏ có thể bị vẽ thành ký tự khác, lông và vân mịn bị làm phẳng. Bộ thử chỉ có 5 ảnh suy giảm mô phỏng, chưa có ảnh điện thoại thật và chưa đo LPIPS. Nên bổ sung Set5, Set14 hoặc DIV2K nếu cần so với các bài báo.

## 6. Ước lượng độ mờ cho chế độ Tự động

**Cách đo.** Làm mờ ảnh thêm một lần bằng Gaussian σ₀ = 1 rồi so độ dốc ở các cạnh mạnh. Cạnh nét yếu đi nhiều, cạnh vốn đã mờ gần như không đổi. Với tỉ số độ dốc R, độ mờ ước lượng là σ = σ₀ / √(R² − 1) ([Zhuo & Sim, 2011](https://doi.org/10.1016/j.patcog.2011.03.009)). Lấy phân vị 25% trong mỗi vùng và vùng nét nhất trong tối đa 9 vùng, nên ảnh chỉ mờ hậu cảnh không bị coi là ảnh mờ.

**Ngưỡng.** 0,80 px, chọn trên 7 ảnh rồi kiểm tra trên 5 ảnh khác. Ảnh nét cho 0,35–0,73, trừ ảnh tường gạch rất mịn (0,93, bị nhận nhầm). Mọi ảnh mờ σ ≥ 1,5 đều vượt ngưỡng. Ảnh trên 4 MP dùng ngưỡng 1,10 vì ảnh điện thoại cỡ đầy đủ luôn hơi mềm ở mức điểm ảnh; con số này **chưa được kiểm chứng trên ảnh thật**.

**Kết quả của Tự động**, trung bình 5 ảnh kiểm tra, độ mạnh 55%:

| Lỗi (kèm JPEG Q85) | Trước | Sau |
|---|---|---|
| Mờ Gaussian σ = 1 | −0,06 dB | **+1,44 dB** |
| Mờ Gaussian σ = 2 | −0,01 dB | **+0,95 dB** |
| Mất nét, bán kính 3 px | +0,01 dB | **+0,45 dB** |
| Rung 9 px (trước khi có mục 7) | 0,00 dB | +0,06 dB |

17/20 ảnh mờ được nhận ra (trước đó 0/20). Riêng rung có hướng gần như không cải thiện, vì mô hình này không khử được rung; mục 7 xử lý phần đó.

## 7. Tự ước lượng vệt rung

**Nguyên lý.** Rung thẳng dài L px theo góc θ là phép tích chập ảnh với một đoạn thẳng. Trong miền tần số, phổ ảnh bị nhân với |sinc|, tạo ra các vạch tối song song: khoảng cách vạch cho biết L, hướng vạch cho biết θ. Đây là ý tưởng kinh điển của [Cannon, 1976](https://doi.org/10.1109/TASSP.1976.1162770).

**Cách làm** (`motion.py`):
1. Cắt ảnh thành các ô 128×128 chồng nhau, nhân cửa sổ Hann, lấy log phổ công suất rồi trung bình. Nội dung riêng của từng ô triệt tiêu dần, còn vạch do rung giữ nguyên.
2. Trừ trung bình theo từng vòng tần số để chỉ còn thành phần có hướng. Bỏ hai trục ngang/dọc, nơi có biên ảnh và lưới JPEG.
3. So tương quan với mẫu của mọi cặp L = 3–30 px, θ = 0–175° (bước 5°), rồi dò mịn từng 1 px và 1°.
4. Khử mờ bằng bộ lọc Wiener sẵn có với L, θ tìm được.

**Khi nào Tự động khử rung.** Độ khớp phải từ 0,80 và các cạnh cắt ngang hướng rung cũng phải mềm. Nút **Ước lượng từ ảnh** báo cả kết quả từ 0,60 kèm nhãn độ tin cậy thấp.

**Kết quả** ở độ mạnh mặc định, ảnh cắt giữa tối đa 384 px, thêm nhiễu σ = 2 và JPEG Q85. Mỗi ô ghi số ảnh được khử rung, mức tăng PSNR trung bình và thấp nhất của các ảnh đó:

| Loại ảnh | 10 ảnh dùng khi chọn ngưỡng | 12 ảnh mới, góc và quỹ đạo mới |
|---|---|---|
| Rung thẳng | 43/50, +2,44 dB (thấp nhất +1,17) | 29/60, +2,46 dB (thấp nhất +0,90) |
| Rung tay gần thẳng | 33/40, +1,79 dB (thấp nhất +0,16) | 21/48, +1,62 dB (thấp nhất −0,16) |
| Rung tay cong nhiều | 1/40, −0,65 dB | 10/48, +0,81 dB (thấp nhất −0,82) |
| Không rung (nét hoặc mờ đều) | 0/40 | 0/48 |

**Đọc kết quả.** Cột phải mới là con số đáng tin, vì ngưỡng được chọn khi đã nhìn cột trái. Tool gần như không khử nhầm, nhưng bỏ sót nhiều. Với rung thẳng, 5 ảnh chụp nhiều chi tiết được nhận ra 25/25; 6 ảnh ít chi tiết, nền phẳng hoặc vốn đã mềm (tế bào, mặt trăng, võng mạc, chữ, bảng màu, đồng hồ) chỉ được 1/30.

**Giới hạn.** Chỉ mô hình hóa một đoạn thẳng, giống nhau trên toàn ảnh. Rung cong, vật chuyển động riêng hoặc máy xoay không khớp giả thiết này. Với `clock_motion.png` của scikit-image, một ảnh đã nhòe sẵn, tool đo được 20 px theo góc 178° nhưng độ khớp 0,798 nên Tự động không khử; khử bằng tay làm rõ viền đồng hồ nhưng để lại vòng bóng.
