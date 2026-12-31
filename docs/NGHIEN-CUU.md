# SR Lab v4 · Những gì bản nâng cấp thật sự làm

## 1. Ba việc khác nhau

**Phóng (resize)** tăng số điểm ảnh đầu ra. **Phục hồi** dự đoán lại giá trị tại các điểm ảnh đang có để giảm suy giảm do nén, nhiễu hoặc mờ. **Chỉnh ảnh** thay đổi tông, màu và tương phản vi mô mà không nhất thiết làm tăng độ trung thực so với một ảnh gốc sạch. Bản v4 có cả ba. Các chế độ 1× chỉ làm hai việc sau: chúng từ chối hệ số khác 1 và có kiểm thử cấm gọi hàm resize. Việc phóng ảnh nằm riêng trong `superres.py`, xem mục 5.

Một ảnh rất nhỏ không đủ thông tin để xác nhận lông mi, chữ hoặc kết cấu đã mất. Làm cạnh nhìn rõ hơn không đồng nghĩa khôi phục một chi tiết thật. Không coi đầu ra AI là bằng chứng đối với khuôn mặt, biển hoặc chữ quan trọng.

## 2. Các nhánh thuật toán và nền tảng

- **Phục hồi AI ở 1×:** dùng trọng số chính thức Real-ESRGAN general-x4v3 và **chuyển đầu ra của lớp cuối về hiệu chỉnh trên lưới 1×**. Mô hình gốc được huấn luyện cho ×4. Bản thích nghi lấy trung bình 16 nhánh hiệu chỉnh sub-pixel theo từng kênh ngay trong trọng số lớp tích chập cuối. Nhờ tính tuyến tính, trung bình các đáp ứng của lớp cuối bằng đáp ứng của trọng số trung bình (trước khi clip). Ứng dụng cộng hiệu chỉnh có điều tiết vào ảnh đầu vào; không dựng ảnh ×4, không resize về 1×. Đây là bản thích nghi, **không phải một mô hình mới được huấn luyện riêng cho phục hồi 1×**. [Mô hình gốc, trọng số và mã nguồn](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md).
- **Giảm nén AI:** DnCNN-3 trên độ chói, tiếp theo là lọc giữ cạnh cho hai kênh màu Cr, Cb dẫn hướng bằng độ sáng đã làm sạch và có chốt chặn tránh lem ở cạnh hai màu cùng độ sáng (mục 10); thích hợp khi JPEG làm mất chất lượng cạnh và vỡ ô màu. [KAIR: JPEG deblocking bằng DnCNN-3](https://github.com/cszn/KAIR/blob/master/main_test_dncnn3_deblocking.py).
- **Khử nhiễu AI:** FFDNet màu; độ mạnh điều khiển mức nhiễu giả định. Phù hợp nhất với nhiễu tương tự dữ liệu huấn luyện, có thể làm mất vân thật trên ảnh khá sạch. [FFDNet](https://arxiv.org/abs/1710.04026) · [KAIR](https://github.com/cszn/KAIR).
- **Giữ thuật toán chuyên biệt:** Non-local Means cho nhiễu, phát hiện pha lưới JPEG để làm mềm ranh giới khối vừa phải, Wiener điều chuẩn cho mờ Gaussian/vệt chuyển động nếu đoán được kernel. Phục hồi kết hợp v3 dùng ba bước giảm lỗi với cường độ hạ bớt; không mặc định tốt nhất. [OpenCV Motion Deblur](https://docs.opencv.org/4.x/d1/dfd/tutorial_motion_deblur_filter.html).
- **Chân dung/Phong cảnh/Ảnh điện thoại:** áp dụng các lớp cơ sở giữ cạnh ở các mức khác nhau. Chân dung giảm tác động ở vùng màu gần da (không phải mask khuôn mặt chính xác), phong cảnh ưu tiên tương phản kết cấu có sẵn, điện thoại nâng tối và kiểm soát nhiễu tần số cao. Không đổi hình học mặt hay sinh thêm mắt/tóc. [He, Sun & Tang: Guided Image Filtering](https://people.csail.mit.edu/kaiming/eccv10/index.html).
- **Tăng chi tiết 1×:** dùng độ nhất quán hướng của cạnh để hạn chế tăng hạt đơn lẻ, chặn quầng sáng/tối bằng giới hạn lân cận. Không chạy dịch vụ bên ngoài.
- **Gợi ý tự động:** lấy vài crop native; đo dấu hiệu hạt trên vùng phẳng, độ mờ của cạnh (mục 6), vệt rung thẳng (mục 7), bước nhảy đủ rõ lặp chu kỳ 8 (mục 10), kiểm tra vùng giống khuôn mặt trên cả ảnh, mặt hoặc ảnh bị tối (mục 11). Số lượng khuôn mặt chỉ là dấu hiệu hướng dẫn bộ lọc, không nhận diện danh tính. Đây không phải bộ chẩn đoán loại mờ.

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

### Mức khử nhiễu của Phục hồi AI

**Vấn đề.** Bảng trên cho thấy Phục hồi AI làm ảnh sạch kém đi. Soi ở 200% thì lông và vân mờ bị xóa phẳng, vì trọng số general-x4v3 coi chúng là nhiễu.

**Cách làm.** Trộn trọng số với bản `wdn` khử nhiễu nhẹ của cùng tác giả, như mục 5. Mạng trộn có 16 nhánh đầu ra; `learned.py` lấy trung bình chúng để giữ lưới 1×. So với PyTorch ở năm mức, sai khác tuyệt đối tối đa 5,4 × 10⁻⁶. Thời gian chạy không đổi.

**Kết quả** trên 15 ảnh của mục 5, cắt giữa tối đa 320 px, Độ mạnh 55%, PSNR trung bình (dB):

| Ảnh vào | Trước xử lý | Khử nhiễu 0% | 50% | 100% | Số ảnh mà 0% hơn 100% |
|---|---|---|---|---|---|
| Sạch | – | **42,39** | 41,38 | 39,85 | 15/15 |
| JPEG Q85 | 40,39 | **39,29** | 38,68 | 37,70 | 15/15 |
| JPEG Q35 | 33,32 | **34,06** | 33,87 | 33,46 | 13/15 |
| Nhiễu σ = 6 | 36,12 | 37,00 | **37,49** | 37,03 | 7/15 |
| Nhiễu σ = 15 | 28,27 | 31,02 | 32,01 | **32,02** | 2/15 |
| Mờ σ = 1 + JPEG Q85 | 30,80 | 31,58 | 32,38 | **32,49** | 2/15 |
| Mờ σ = 1,2 + nhiễu σ = 8 + JPEG Q60 | 27,93 | 28,44 | 29,02 | **29,66** | 0/15 |

**Vân mờ còn lại.** Lấy phần tư vùng có vân yếu nhất của mỗi ảnh (13 ảnh có vân đo được), Độ mạnh 100%. Trên ảnh sạch, mức 0% giữ trung vị 92% độ gắt của vân, mức 100% giữ 68%; trên ảnh JPEG Q85 là 83% và 68%. Mức 0% giữ nhiều hơn ở 10/13 và 11/13 ảnh; ảnh sỏi và cỏ thì ngược lại.

**Đọc kết quả.**
- Ảnh khá sạch hoặc chỉ bị nén JPEG: để 0–25%. Ảnh mờ, hoặc nhiều lỗi cùng lúc: để 100%.
- Với ảnh sạch và JPEG Q85, mọi mức đều kém ảnh vào. Khử nhiễu nhẹ chỉ bớt hại; tốt nhất là không chạy Phục hồi AI trên ảnh vốn đã đẹp.
- Mặc định của thanh này là **Tự động**, xem mục 5. Riêng cách xử lý **Tự động** ở 1× chỉ chọn Phục hồi AI khi ảnh mờ, nên luôn dùng 100% và bỏ qua thanh này.

## 5. Super Resolution ×2/×4

**Kiến trúc.** Real-ESRGAN general-x4v3 (SRVGGNetCompact) có 34 lớp tích chập 3×3, 64 kênh, PReLU. Mọi lớp chạy trên lưới ảnh nhỏ; lớp cuối cho 48 kênh = 3 màu × 16 vị trí con. PixelShuffle xếp 16 vị trí đó thành ô 4×4 điểm ảnh mới, rồi cộng với ảnh nhỏ phóng nearest. Kết quả ×2 là trung bình từng ô 2×2 của lưới ×4. Đầu ra: `bicubic + độ_mạnh × (AI − bicubic)`. Từ 2026-12-24, Phóng bằng AI còn sửa đầu ra này theo ảnh gốc (phần *Đối chiếu với ảnh gốc* bên dưới); các bảng khác của mục 5 được đo trước khi có bước đó.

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

### Mức khử nhiễu của AI

**Vấn đề.** Bản general-x4v3 luôn khử nhiễu mạnh. Trên ảnh sạch, nó coi lông, hạt phim và vân mịn là nhiễu rồi làm phẳng.

**Cách làm** (`engine._mix`). Tác giả Real-ESRGAN công bố hai bản huấn luyện của cùng một mạng: `x4v3` khử nhiễu mạnh, `wdn-x4v3` khử nhẹ. Trộn **trọng số** của hai mạng, không phải trộn hai ảnh kết quả:

`W = d × W_x4v3 + (1 − d) × W_wdn`, với d là mức khử nhiễu.

Đây là nội suy mạng ([Deep Network Interpolation, Wang và cộng sự, CVPR 2019](https://arxiv.org/abs/1811.10515)), cũng là cách tùy chọn `--denoise_strength` của tác giả hoạt động. Ưu điểm: mức nào cũng chỉ chạy mạng một lần, nên không chậm hơn; mỗi mức mới chỉ cần khoảng 1 giây chuẩn bị trên GPU. So với PyTorch dùng hai checkpoint gốc ở năm mức d, sai khác tuyệt đối tối đa là 2,4 × 10⁻⁵.

**Kết quả** trên 15 ảnh: 5 ảnh ở bảng đầu mục 5, thêm 6 ảnh của scikit-image và scikit-learn (grass, gravel, brick, camera, china, flower) và 4 ảnh nền Windows. Cắt giữa tối đa 384 px. "Nhiễu" là mờ + thu nhỏ + nhiễu σ + JPEG Q90. PSNR trung bình (dB) ở Độ mạnh 100%:

| Phép thử | Bicubic | Khử nhiễu 0% | 50% | 100% | Số ảnh mà 0% hơn 100% |
|---|---|---|---|---|---|
| ×2, chỉ thu nhỏ | 32,09 | **30,56** | 29,76 | 29,28 | 12/15 |
| ×2, nhiễu σ = 6 | 28,51 | 28,66 | **29,34** | 29,19 | 7/15 |
| ×2, nhiễu σ = 12 | 26,47 | 26,84 | 28,37 | **28,52** | 3/15 |
| ×4, chỉ thu nhỏ | 27,92 | **26,59** | 26,06 | 25,88 | 10/15 |
| ×4, nhiễu σ = 6 | 25,52 | 25,13 | **25,93** | 25,88 | 6/15 |
| ×4, nhiễu σ = 12 | 24,18 | 23,58 | 25,23 | **25,55** | 1/15 |

(Chữ đậm là mức khử nhiễu tốt nhất, không tính bicubic.)

**Đọc kết quả.**
- Ảnh sạch hợp với khử nhẹ, ảnh nhiễu cần khử mạnh. Vì vậy đây là thanh trượt chứ không phải một con số cố định. Tác giả đặt mặc định 50%; giao diện SR Lab để **Tự động** (phần dưới), còn API và các bảng số liệu khác trong tài liệu này dùng 100%.
- Ở ảnh sạch, bản khử mạnh vẽ cạnh gắt hơn ảnh gốc: năng lượng tần số cao bằng 1,16 lần ảnh gốc (×2), còn bản khử nhẹ là 1,02 lần. Điều này phù hợp với việc PSNR ở 0% cao hơn.
- SSIM ở ảnh sạch gần như không đổi (0,891 so với 0,887 ở ×2), ở ảnh nhiễu σ = 12 thì 0% kém hẳn (0,694 so với 0,839).
- Ở Độ mạnh 50%, khác biệt nhỏ hơn: với ảnh sạch ×2, 0% chỉ hơn 100% ở 6/15 ảnh.

**Vân giữ lại không có nghĩa là vân đúng.** Trên vùng vân mịn của 7 ảnh (28 phép thử), độ tương quan với ảnh gốc ở 0% thấp hơn ở 100% trong 21 phép thử. Ảnh nhìn tự nhiên hơn vì còn hạt và lông, nhưng từng sợi vẫn là phỏng đoán.

**Không dùng cho Chữ & tài liệu.** Trên 4 trang chữ tiếng Việt, 100% cho PSNR cao nhất ở cả bốn phép thử (×2/×4, sạch/điện thoại), nên chế độ đó luôn dùng 100%. Phục hồi AI ở 1× có thanh tương tự (mục 4), tab Video thì chưa.

### Tự chọn mức khử nhiễu

**Quy tắc** (`recommendations.denoise_level`), đo trên ảnh vào:
1. **Vân:** tỉ lệ diện tích có vân mịn nổi rõ hơn hạt nhiễu. Dưới 15% thì dùng 100%, vì ảnh toàn mảng mịn không có gì để giữ, còn khử nhẹ thì để lại hạt.
2. Còn lại, mức tăng dần từ 25% tới 100% khi độ mờ của cạnh (mục 6) đi từ σ = 0,65 tới 0,85, hoặc nhiễu ước lượng đi từ 2 tới 10 mức xám, lấy cái cao hơn. Làm tròn về 25, 50, 75 hoặc 100%, vì mỗi mức mới mất khoảng 1 giây chuẩn bị.
3. Phóng trên ×2: 100% (thêm sau, xem phần *Đối chiếu với ảnh gốc*).
4. Không đo được độ mờ, hoặc vừa chạy một bước trước khi phóng: 100%. Sau khử rung, mức 25% kém 100% trung bình 1,1 dB (24 ảnh, Độ mạnh 55%).

Bản đầu chưa có điều kiện 1. Nó tốt trên 15 ảnh dùng để chọn ngưỡng nhưng làm ảnh nền mịn có hạt kém đi tới 3,5 dB trên 13 ảnh khác, nên điều kiện này được thêm và ngưỡng được chọn lại trên cả 28 ảnh.

**Kiểm tra** trên 24 ảnh của scikit-image và Windows. Nhiều ảnh trùng với bộ 28 ảnh, nhưng cắt ở vị trí và tỉ lệ khác. Mỗi ảnh có 10 kiểu lỗi (sạch, JPEG Q85 và Q50, nhiễu σ = 3, 6, 10, 20, mờ σ = 1 và 2, hỗn hợp), tức 240 phép thử mỗi dòng. Thay đổi so với luôn dùng 100%:

| Chế độ | Độ mạnh | PSNR trung bình | SSIM trung bình | Tốt hơn / kém hơn quá 0,1 dB | Kém nhất |
|---|---|---|---|---|---|
| Phục hồi AI 1× | 55% | +0,16 | 0,000 | 40 / 2 | −0,11 |
| Phục hồi AI 1× | 100% | +0,24 | +0,001 | 47 / 1 | −0,16 |
| ×2 | 55% | +0,02 | −0,001 | 18 / 4 | −0,31 |
| ×2 | 100% | +0,13 | 0,000 | 39 / 4 | −0,26 |
| ×4 | 55% | 0,00 | −0,001 | 12 / 18 | −0,43 |
| ×4 | 100% | +0,09 | −0,002 | 48 / 5 | −0,41 |

**Đọc kết quả.** Phần lớn ảnh vẫn được chọn 100% nên trung bình thay đổi ít. Lợi nhất là Phục hồi AI 1× trên ảnh sạch (+0,56 dB) và JPEG Q85 (+0,32 dB) ở Độ mạnh 55%. Khi phóng ×4 ở 55%, tự chọn không hơn 100% theo số đo. Mọi lỗi đều là mô phỏng.

### Bước trước khi phóng

**Câu hỏi.** Mạng phóng ảnh đã tự khử nhiễu, vết nén và mờ mềm. Vậy phục hồi trước rồi mới phóng có lợi không?

**Đo để chọn**, ×2, 15 ảnh như trên, lỗi thêm vào ảnh nhỏ. Mỗi ô là thay đổi PSNR so với phóng thẳng, ở Độ mạnh 50%:

| Bước trước | Ảnh hợp với bước đó | Ảnh không hợp |
|---|---|---|
| Khử rung, biết đúng góc và độ dài | rung 9 px: **+1,55 dB**, tốt hơn 15/15 | – |
| Khử nhiễu AI (FFDNet) | nhiễu σ = 15: **+1,12 dB**, tốt hơn 15/15 | sạch, mờ, JPEG, nhiễu nhẹ: −1 đến −2 dB |
| Giảm nén AI (DnCNN-3) | JPEG Q30: +0,18 dB | ảnh sạch: −0,15 dB |
| Phục hồi AI 1× | mờ σ = 1,5: ngang nhau | hầu hết các lỗi khác: −1 đến −3 dB |

Phục hồi AI 1× là chính mạng dùng để phóng, nên chạy trước chỉ làm phẳng ảnh thêm một lần. Vì vậy nó không có trong danh sách.

**Quy tắc Tự động** (`recommendations.before_upscaling`), không khớp thì phóng thẳng:
1. Nhiễu ước lượng từ 9 mức xám (nhiễu thật khoảng σ = 13): khử nhiễu bằng FFDNet với σ = nhiễu × (1,4 − 0,8 × Độ mạnh). AI càng chiếm nhiều thì bước này càng nhẹ, vì mạng phóng cũng khử nhiễu. Nếu mức ở phần "Hạt vừa phải" cao hơn thì dùng mức đó. Trang chữ có cách đo riêng, xem mục 18; ảnh khác có từ 10% điểm ảnh giống hệt điểm bên cạnh thì được bỏ qua.
2. Nhiễu dưới 3,8 và chắc chắn có rung thẳng (mục 7): khử rung ở mức 75%.
3. Ảnh chụp chữ bị mờ (mục 13): làm rõ chữ ở mức 55%.
4. Có hạt nhìn thấy được nhưng chưa tới mức ở điểm 1: khử vừa đủ để hạt mất đi, xem "Hạt vừa phải" bên dưới.

**Kiểm tra** trên 13 ảnh cho mỗi loại lỗi, lấy từ scikit-image và ảnh nền Windows. Chúng không nằm trong bảng trên, nhưng một phần đã được dùng khi chọn điều kiện nhận rung. Ảnh rung có thêm nhiễu σ = 2 và JPEG Q85. Chỉ tính các ảnh được chọn bước trước:

| Lỗi | Hệ số | Độ mạnh | Số ảnh được xử lý | Phóng thẳng | Có bước trước | Thay đổi thấp nhất |
|---|---|---|---|---|---|---|
| Rung 5–16 px | ×2 | 55% | 7/26 | 26,92 | **29,04** | +1,00 |
| Rung 5–16 px | ×4 | 55% | 4/26 | 25,17 | **27,60** | +2,05 |
| Nhiễu σ = 20 | ×2 | 55% | 13/13 | 31,72 | **35,00** | +0,19 |
| Nhiễu σ = 20 | ×2 | 100% | 13/13 | 33,88 | **35,71** | +0,06 |
| Nhiễu σ = 20 | ×4 | 55% | 13/13 | 30,72 | **33,39** | +0,14 |
| Nhiễu σ = 20 | ×4 | 100% | 13/13 | 32,51 | **34,20** | −0,25 |

**Đọc kết quả.** Khi bước trước được chọn, ảnh gần như luôn tốt lên. Ảnh rung bị bỏ sót nhiều (×2 chỉ xử lý 7/26), vì tool chỉ làm khi chắc chắn và ảnh thử khá nhỏ. Ở một lượt đo trước đó, một ảnh kém đi 6 dB vì vệt rung bị đoán thành 30 px; điều kiện về độ dài ở mục 7 được thêm sau lượt đó. Mức tăng trung bình ở phần nhiễu lớn hơn ảnh đời thường, do nhiều ảnh nền Windows là mảng màu mịn; trên ảnh nhiều chi tiết chỉ khoảng 0,3–0,6 dB. Ảnh chụp kín cỏ hoặc sỏi vẫn có thể bị coi là nhiều hạt.

**Giới hạn.** Mọi lỗi đều là mô phỏng. Phép đo PSNR/SSIM trong app không gồm bước này.

**Chữ mờ.** 24 trang giả lập chữ nhỏ (cỡ 20 px, bốn phông, nền tối và nền sáng), phóng ×2 rồi để Tesseract đọc. Mỗi ô là tỉ lệ ký tự sai khi phóng luôn → khi làm rõ chữ trước:

| Độ mờ | Bicubic | AI 55% | Chữ & tài liệu 50% |
|---|---|---|---|
| 1,2 px | 0,072 → 0,065 | 0,066 → 0,070 | 0,069 → 0,063 |
| 2 px | 0,172 → **0,117** | 0,142 → **0,116** | 0,140 → **0,114** |
| 2,8 px | 0,774 → **0,565** | 0,783 → **0,577** | 0,769 → **0,584** |

Với AI, 19 trang đọc tốt hơn và 3 trang kém đi, cả ba đều chỉ mờ 1,2 px. Mờ nặng thì vẫn sai hơn một nửa số ký tự: dễ đọc hơn, không phải đọc được hết.

**Hạt vừa phải.** Ảnh thật số 3 (chân dung 365 × 547 có hạt thô) chỉ đo được nhiễu 1,5 nên bị phóng thẳng, và hạt còn nguyên trên da. Mạng phóng khử tốt hạt mịn từng điểm ảnh, nhưng để lại phần lớn hạt vón cục.

*Đo hạt bằng chính mạng phóng* (`superres.grain`): phần mạng bỏ đi ở chỗ phẳng nhất của từng mức sáng là hạt; chỗ mạng giữ lại vân là chi tiết. Phép đo cũng cho biết hạt mịn (khoảng 1) hay vón cục (khoảng 0,5). Ảnh lớn chỉ đo bốn ô 320 px. Phép đo hạt cũ được chạy trước để loại nhanh ảnh không có hạt.

*Quy tắc* (`superres.grain_strength`, dùng chung cho 1× và trước khi phóng): hạt từ 2,1 mức xám trở lên thì khử bằng FFDNet. Ba ảnh thật có hạt rõ đo được 2,8–3,2; 31 ảnh còn lại từ 2,0 trở xuống.

*Chọn mức khử bằng cách thử.* Hạt cùng cường độ nhưng vón cục to hơn thì cần khử mạnh hơn, nên một công thức theo mức hạt không đủ. Tool khử thử các ô đã đo ở 10%, 20%, 30%… và xem độ nhám ở chỗ có hạt giảm bao nhiêu sau mỗi bước. Khi còn hạt, mỗi bước giảm nhiều; hết hạt thì đường này phẳng ra, và khử thêm chỉ làm mòn da, vải. Mức được chọn là chỗ bước giảm còn dưới 40% của bước dốc nhất.
- Mức trần là hạt × (0,12 + 0,30 × (0,9 − độ mịn)), không quá 80%.
- Nếu tới trần mà đường vẫn dốc và còn từ 30% độ nhám, đó là vân thật như lông, vải. Khi đó mức khử không quá 40%, hoặc hạt/12 nếu hạt rất nặng.

*Kiểm tra* trên 17 ảnh không dùng để khớp cách chọn mức: 11 ảnh gốc điện thoại và 6 ảnh qua Zalo, thu nhỏ rồi thêm hạt và lưu JPEG Q90. Mỗi ô ghi thay đổi PSNR trung bình của cả 17 ảnh và ca thấp nhất, so với không khử. "Cũ" là quy tắc trước đó: 20–35% ở 1×, tối đa 50% trước khi phóng.

| Hạt thêm vào | 1× cũ | 1× mới | ×2 cũ | ×2 mới |
|---|---|---|---|---|
| Không thêm | −0,25 (−2,54) | **−0,04** (−0,68) | 0 | 0 |
| Mịn, σ ≈ 7 | +2,87 (0) | **+3,16** (0) | +0,29 (−0,06) | **+0,58** (−0,25) |
| Vón cục, σ ≈ 6 | **+1,58** (0) | +1,38 (0) | +0,20 (−0,03) | **+0,31** (−0,17) |
| Hạt màu, σ ≈ 9 | +2,03 (+0,69) | **+4,05** (+0,91) | +0,94 (0) | **+1,61** (0) |
| Hạt màu, σ ≈ 14 | +1,62 (+1,30) | **+4,69** (+1,63) | +0,37 (+0,04) | **+1,71** (+0,35) |

Ngưỡng 2,1 và cách xử lý vân thật được chỉnh sau khi đã xem một phần các ảnh này, nên bảng không hoàn toàn độc lập. Hạt vón cục vẫn bị bỏ sót ở khoảng một phần ba số ảnh.

*Vết nén nặng* (JPEG Q50 trở xuống) đôi khi bị nhận là hạt. Với giới hạn 40% ở trên, phóng ×2 các ảnh đó thay đổi từ −0,08 đến +0,30 dB; trước khi có giới hạn, ca xấu nhất là −0,62 dB.

*Bài học từ ảnh đèn LED.* Bản đầu tiên coi thảm đèn LED trong ảnh nhỏ, nén mạnh là hạt. PSNR chỉ giảm 0,3–0,75 dB nhưng nhìn bằng mắt thì đèn biến mất. Vì vậy có thêm hai điều kiện: hạt phải xuất hiện ở các mức sáng chiếm ít nhất 65% ảnh, và các chấm không được lệch hẳn về phía sáng. Hạt thật vừa có chấm sáng vừa có chấm tối (độ lệch quanh 0), còn đèn toàn chấm sáng (0,35–0,74). Trên 444 bản thu nhỏ và nén lại của 31 ảnh thật không có hạt rõ, chỉ hai bản bị nhận nhầm: cùng một ảnh tán lá, thu còn 300–420 px và nén hai lần. Không ảnh đèn nào bị nhầm.

*Nhìn bằng mắt.* Ảnh hòa nhạc 04 được khử 66% thay cho 35% (1×) và 47% (khi phóng): vân ngoằn ngoèo mất gần hết, chỉ còn vài vệt mờ ở chỗ tối nhất. Ảnh 09 và ảnh số 3 được khử 47–48% và sạch hạt. Đổi lại, da trông mịn hơn ảnh gốc.

*Thời gian.* Với ảnh có hạt rõ, việc thử mất thêm khoảng 2–3 giây; ảnh không có hạt gần như không đổi.

### Chế độ Chữ & tài liệu

**Vấn đề.** AI 100% vẽ nét chữ sắc nhưng sai: dấu chấm của chữ i biến mất, dấu ngã thành dấu ngang. Mạng không bị buộc phải khớp với ảnh nhỏ đã cho.

**Cách làm** (`superres._match_input`). Bắt đầu từ bản trộn bicubic + AI như trên, rồi lặp 6 lần *chiếu ngược* ([Irani và Peleg, 1991](https://doi.org/10.1016/1049-9652(91)90045-L)):

1. Thu nhỏ ảnh đang có bằng trung bình ô, lấy ảnh gốc trừ đi được sai số `d`.
2. Nhân `d` với trọng số `d² / (d² + T²)`, T = 12 mức xám.
3. Phóng `d` bằng bicubic rồi cộng vào ảnh.

Sai số lớn thường là nét chữ bị vẽ sai nên được sửa gần như trọn vẹn. Sai số nhỏ thường là hạt nhiễu và vết JPEG nên bị giữ lại, nếu không chúng sẽ bị chép ngược vào ảnh ra. Chia ô có chồng lấn 18 px nên không có đường nối. Phần này thêm 2,6–3,7 giây cho ảnh ra 40 MP.

**Chọn tham số** trên 12 trang riêng (Arial, Times, Calibri, Tahoma, Arial đậm). Đã thử và bỏ: chặn theo min/max lân cận, khử nén bằng DnCNN-3 trước, đẩy điểm ảnh về hai mức mực/giấy. Cả ba đều không giảm lỗi đọc so với cách trên.

**Cách đo.** 12 trang tiếng Anh dựng bằng 6 phông khác (Verdana, Georgia, Cambria đậm, Segoe UI, Trebuchet, Arial nghiêng), có chữ sáng trên nền tối và nền sáng không đều. Thu nhỏ rồi phóng lại như bảng trên, sau đó cho bộ đọc chữ (OCR) có sẵn của Windows đọc. Tỉ lệ lỗi ký tự là số ký tự phải thêm, xóa hoặc sửa, chia cho độ dài câu gốc; ngay cả trang gốc cũng bị đọc sai 1,7% (cỡ chữ của phép ×2) và 0,4% (×4).

| Lỗi ký tự khi đọc (thấp hơn là tốt) | Bicubic | Lanczos | AI 50% | AI 100% | Chữ & tài liệu 50% |
|---|---|---|---|---|---|
| ×2, chỉ thu nhỏ | 12,0% | 10,0% | 9,0% | 10,5% | **6,2%** |
| ×2, điện thoại | 27,8% | 25,2% | 17,9% | 22,2% | **16,8%** |
| ×4, chỉ thu nhỏ | 6,9% | 5,4% | 7,0% | 9,4% | **5,2%** |
| ×4, điện thoại | 17,8% | 15,2% | 16,5% | 17,9% | **13,0%** |

PSNR / SSIM trên cùng 12 trang:

| Phép thử | Bicubic | AI 50% | Chữ & tài liệu 50% |
|---|---|---|---|
| ×2, chỉ thu nhỏ | 22,27 / 0,901 | 25,21 / 0,958 | **25,79 / 0,959** |
| ×2, điện thoại | 20,56 / 0,808 | **23,77 / 0,925** | 22,83 / 0,883 |
| ×4, chỉ thu nhỏ | 20,35 / 0,839 | 22,90 / 0,920 | **23,31 / 0,921** |
| ×4, điện thoại | 18,97 / 0,750 | **21,72 / 0,883** | 21,08 / 0,832 |

**Đọc kết quả.** So với AI 50%, số trang đọc tốt hơn / kém hơn là 12/0, 7/4, 7/2 và 11/0 theo thứ tự bốn phép thử. Ở ảnh sạch, PSNR cũng tăng. Ở ảnh có nhiễu, PSNR giảm 0,6–0,9 dB vì một phần hạt quay lại, dù chữ dễ đọc hơn: hai thước đo này không luôn đi cùng nhau. Trang chữ `page` của scikit-image ở ×4 (ca thua ở trên) được kéo từ 18,10 lên 18,48 dB nhưng vẫn chưa bằng bicubic (18,53).

**Gợi ý trang chữ** (`recommendations.is_document`). Chia ảnh thành ô 32×32; một ô giống chữ khi phần lớn là một mức nền phẳng, mực chỉ nằm về một phía của mức nền và mỗi hàng cắt qua mực nhiều lần. Trên dữ liệu không dùng khi chọn ngưỡng, nó nhận đúng 30/30 bản dựng trang chữ và không báo nhầm tệp nào trong 36 tệp ảnh nền của Windows. Khi chọn ngưỡng đã thấy nó nhầm ảnh tường gạch và tên lửa, và bỏ sót ảnh chụp chữ viết tay, nên đây chỉ là gợi ý.

**Giới hạn.** Trang thử đều dựng bằng phông máy tính, lỗi là mô phỏng; chưa đo trên ảnh chụp tài liệu thật (cong, bóng đổ, nghiêng). OCR trên máy thử chỉ có tiếng Anh, nên dấu tiếng Việt mới được đo bằng PSNR/SSIM (4 trang), chưa đo khả năng đọc.

### Đối chiếu với ảnh gốc cho Phóng bằng AI

**Vấn đề.** Trên ảnh sạch, AI 55% thua bicubic ở ×1,5 và ×2. Mạng làm lệch màu nét mảnh và xóa vân mịn dù ảnh gốc còn thấy rõ. Chữ & tài liệu tránh được lỗi này nhờ chiếu ngược, nhưng trọng số của nó chép hạt trở lại.

**Cách làm** (`superres._noise_floor`, `superres._match_input`). Vẫn thu nhỏ ảnh phóng, so với ảnh gốc rồi cộng phần lệch vào, hai vòng (thêm vòng không đổi kết quả), khác ở ba điểm:

1. **Trọng số theo vùng.** `P` là bình phương phần lệch, trung bình trên ba màu và cửa sổ 5×5. Trọng số là `max(P − T², 0) / P` (bộ lọc Wiener): chỉ lấy phần lệch mà nhiễu không giải thích được.
2. **T đo riêng cho từng ảnh**: 1,2 × mức hạt mà mạng vừa xóa, cộng chỉ số ô vuông JPEG (mục 10). Mức hạt là độ lệch ở 10% vùng phẳng nhất của từng khoảng độ sáng, lấy giá trị giữa của các khoảng (xem **Ảnh có hạt và mảng đen** bên dưới).
3. **Ảnh phóng được làm mờ nhẹ (σ = 0,4 điểm ảnh gốc) trước khi so.** Ảnh chụp thật luôn hơi mềm. Nếu so thẳng, tool coi phần mạng làm nét là sai và kéo độ mờ trở lại: trang chữ mềm kém đi tới 1,3 dB. Đoán σ theo từng ảnh giúp trang chữ thêm nhưng làm vài ảnh chụp kém đi gần 1 dB, nên giữ cố định.

**Kiểm tra** trên 15 ảnh không dùng khi chọn tham số (8 ảnh điện thoại thật đã thu nhỏ để làm ảnh sạch, 3 ảnh scikit-image, 4 ảnh nền Windows). Độ mạnh 55%, khử nhiễu Tự động, PSNR (dB) / SSIM:

| Phép thử | Bicubic | AI trước đây | AI có đối chiếu | Chữ & tài liệu |
|---|---|---|---|---|
| ×1,5, chỉ thu nhỏ | 36,56 / 0,948 | 35,72 / 0,946 | **37,26 / 0,955** | 36,80 / 0,952 |
| ×1,5, nhiễu σ = 6 | 32,58 / 0,862 | 34,29 / 0,913 | **34,54 / 0,916** | 33,85 / 0,890 |
| ×1,5, điện thoại | 32,59 / 0,886 | 33,56 / 0,900 | **33,92 / 0,902** | 33,76 / 0,902 |
| ×2, chỉ thu nhỏ | 33,73 / 0,911 | 33,26 / 0,914 | **34,57 / 0,926** | 34,30 / 0,920 |
| ×2, nhiễu σ = 6 | 30,87 / 0,832 | 32,40 / 0,882 | **32,62 / 0,885** | 32,11 / 0,861 |
| ×2, điện thoại | 30,72 / 0,841 | 31,60 / 0,862 | **31,91 / 0,863** | 31,78 / 0,861 |
| ×4, chỉ thu nhỏ | 29,39 / 0,810 | 29,44 / 0,827 | **30,28 / 0,838** | 30,23 / 0,835 |
| ×4, nhiễu σ = 6 | 27,91 / 0,760 | 29,04 / 0,806 | **29,25 / 0,812** | 28,93 / 0,791 |
| ×4, điện thoại | 27,57 / 0,749 | 28,30 / 0,777 | **28,68 / 0,779** | 28,51 / 0,772 |

Tính cả ảnh mềm và JPEG Q80 (225 phép thử, đo với cách đo hạt đầu tiên), cách mới có PSNR cao hơn cách cũ ở 205, trung bình +0,64 dB, kém nhất −0,33 dB. Ở Độ mạnh 100%, trung bình +1,56 dB.

**Trang chữ** (4 trang tiếng Việt dựng bằng máy): trung bình +0,50 dB, nhưng trang vừa mềm vừa có nhiễu kém đi 0,15 dB ở ×4 và 0,41 dB ở ×2, SSIM giảm khoảng 0,03. Chưa đo khả năng đọc (OCR) của cách mới.

**Ảnh qua ứng dụng chat** (nén hai lần, 14 ảnh dùng khi chọn tham số): +0,3 đến +0,5 dB khi lần nén đầu ở Q85, gần như không đổi khi ở Q60 trở xuống.

**Trên 17 ảnh thật** (đều đã qua ứng dụng chat, không có bản chuẩn, ×2): 12 ảnh gần như không đổi, trung bình lệch dưới nửa mức xám. Đốm đèn đêm, lưới giày và khe cửa chớp giống ảnh gốc hơn; đổi lại các vạch sọc bớt đậm so với cách cũ.

**Ảnh có hạt và mảng đen.** Bản đầu lấy 10% vùng phẳng nhất của cả ảnh. Với một ảnh sân khấu, đó là các mảng đen không có hạt, nên hạt trên da và phông bị coi là chi tiết rồi chép trở lại. Hai thay đổi:

- **Đo riêng từng khoảng độ sáng** rồi lấy giá trị giữa.
- **Chỉ tính nơi mạng đã xóa bớt kết cấu** (còn dưới 83%). Mạng giữ lại 47–80% kết cấu của hạt nhưng 84–97% của chi tiết thật. Thiếu điều kiện này, thảm đèn LED bị coi là hạt và mất gần hết phần cải thiện.

Hạt phim giả lập (thô, một màu, không có ở vùng đen), ×2, Độ mạnh 55%, 15 ảnh không dùng khi chọn. Mỗi ô là mức hơn so với không đối chiếu (dB), trong ngoặc là ảnh kém nhất:

| Phép thử | Cách đo đầu tiên | Cách đo hiện tại |
|---|---|---|
| Ảnh sạch | +1,49 (+0,23) | +1,48 (+0,23) |
| Hạt vừa | −0,12 (−1,05) | +0,07 (−0,14) |
| Hạt nặng | −0,57 (−2,15) | −0,16 (−0,64) |
| Hạt vừa, có mảng đen | −0,62 (−3,51) | −0,01 (−1,65) |
| Hạt nặng, có mảng đen | −1,16 (−3,28) | −0,24 (−0,72) |

Ảnh nhiều hạt nặng vẫn kém đi một chút khi đối chiếu. Trong 21 ảnh thật chỉ ảnh sân khấu đổi rõ: hạt ở phông giảm từ 5,0 xuống 3,7 (không đối chiếu là 3,4, bicubic là 5,7).

**Khử nhiễu khi phóng trên ×2.** Đo lại trên 15 ảnh kiểm tra ở ×4: mức 100% hơn mức tự chọn cũ 0,06–0,09 dB và SSIM cao hơn 0,002–0,006 ở cả tám loại lỗi. Trên ảnh thật, mức 25% để lại vân ô lưới trên tường và da. Vì vậy trên ×2, Tự động luôn chọn 100%.

**Hệ số của chỉ số ô vuông** (`_BLOCK_LEVELS`). Chỉ số này là phần trăm, còn T là mức xám, nên phép cộng ngầm coi 1% bằng 1 mức xám. Đã đo lại hệ số đó trên 32 ảnh sạch và 4 trang chữ, nén rồi phóng ×2 ở Độ mạnh 55%. Bảng ghi PSNR trung bình trên 32 ảnh so với hệ số 1 (dB):

| Ảnh vào | Hệ số 0 | 0,5 | 1,5 |
|---|---|---|---|
| Sạch | +0,01 | 0,00 | 0,00 |
| JPEG Q75 | −0,20 | −0,06 | +0,02 |
| JPEG Q50 | −0,33 | −0,07 | +0,01 |
| JPEG Q30 | −0,42 | −0,07 | +0,01 |

Giảm hệ số không giữ thêm chi tiết thật mà chép vết nén trở lại, kể cả ở ảnh nén vừa. Tăng lên 1,5 gần như không lợi thêm, có ảnh kém đi 0,33 dB, và ở ×4 trung bình kém đi 0,01–0,02 dB. Trang chữ lệch không quá 0,03 dB. Vì vậy giữ hệ số 1, chỉ ghi rõ thành hằng số.

**Chi phí:** thêm khoảng 1–2 giây cho ảnh 5 MP ở ×2. Tab Video không dùng bước này.

### Kích thước ngoài ×2 và ×4

Mạng chỉ cho ra lưới ×4 (×2 là trung bình của lưới đó). Với hệ số khác, tool phóng lên mức gần nhất phía trên, ×2 hoặc ×4, rồi thu về đúng số điểm ảnh. **Vừa 4K** lấy hệ số 3840 / cạnh dài, nên thường là số lẻ.

**Cách đo.** Như phần trên, nhưng ảnh chuẩn được cắt đúng bằng kích thước mà ảnh nhỏ phóng lên. Nếu không, ảnh phóng lệch tới 2 px so với ảnh chuẩn và điểm AI bị thấp giả. Dữ liệu là 10 ảnh (6 ảnh điện thoại thật đã thu nhỏ để làm ảnh sạch, 4 ảnh scikit-image) và 4 trang chữ dựng bằng máy. Độ mạnh 55%, PSNR (dB) / SSIM:

| Phép thử | Bicubic | Phóng bằng AI | Chữ & tài liệu |
|---|---|---|---|
| ×1,5 ảnh, chỉ thu nhỏ | 33,37 / 0,951 | 33,58 / 0,954 | **34,72 / 0,960** |
| ×1,5 ảnh, điện thoại | 30,42 / 0,882 | 31,23 / **0,905** | **31,40** / 0,903 |
| ×3 ảnh, chỉ thu nhỏ | 28,31 / 0,835 | 28,62 / 0,853 | **29,11 / 0,859** |
| ×3 ảnh, điện thoại | 26,73 / 0,754 | 27,29 / **0,789** | **27,37** / 0,779 |
| ×1,5 trang chữ, chỉ thu nhỏ | 23,95 / 0,959 | 26,79 / 0,980 | **28,46 / 0,986** |
| ×1,5 trang chữ, điện thoại | 21,47 / 0,898 | **25,35 / 0,964** | 24,66 / 0,944 |
| ×3 trang chữ, chỉ thu nhỏ | 17,39 / 0,800 | 19,67 / 0,900 | **20,34 / 0,909** |
| ×3 trang chữ, điện thoại | 16,24 / 0,691 | **18,65 / 0,859** | 18,25 / 0,802 |

**Đọc kết quả.** Trên ảnh chụp sạch, Phóng bằng AI chỉ hơn bicubic 0,2–0,3 dB và thua ở 3/10 ảnh. Trên ảnh giống ảnh điện thoại, nó hơn 0,6–0,8 dB. Ở 100%, PSNR trên ảnh chụp thấp hơn bicubic, giống ×2 và ×4.

**Khi thu về đúng cỡ.** Cả hai chế độ AI được sửa theo ảnh gốc ở ×2 hoặc ×4 trước, rồi mới thu nhỏ bằng Lanczos. Bản đầu của Phóng bằng AI dùng trung bình theo diện tích và trộn bicubic ở cỡ cuối; bảng trên là số đo của bản đó. Bước đối chiếu thay cho cách trộn này và cao điểm hơn (phần trên).

**Giới hạn.** Trên 17 ảnh điện thoại thật phóng vừa 4K không có bản chuẩn, chỉ xem bằng mắt một số vùng cắt: cạnh gọn và nền sạch hơn bicubic, chênh lệch nhỏ vì hệ số chỉ khoảng ×1,5.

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

**Khi nào Tự động khử rung.** Cần đủ bốn điều kiện: độ khớp từ 0,80; cạnh cắt ngang hướng rung phải mềm; và mềm hơn cạnh theo hướng vuông góc ít nhất 1,35 lần (1,10 lần nếu độ khớp từ 0,90). Điều kiện thứ ba có vì rung thẳng chỉ làm nhòe một hướng, còn ảnh mịn đều hoặc có vân thì mềm cả hai. Điều kiện thứ tư là khử thử phải hợp lý (xem **Khử thử rồi mới tin** bên dưới). Độ dài tìm được từ 29 px trở lên cũng không được tin, vì vệt thật có thể dài hơn khoảng dò. Nút **Ước lượng từ ảnh** báo cả kết quả từ 0,60 kèm nhãn độ tin cậy thấp.

**Kết quả** ở độ mạnh mặc định, ảnh cắt giữa tối đa 384 px, thêm nhiễu σ = 2 và JPEG Q85. Mỗi ô ghi số ảnh được khử rung, mức tăng PSNR trung bình và thấp nhất của các ảnh đó:

| Loại ảnh | 10 ảnh dùng khi chọn ngưỡng | 12 ảnh mới, góc và quỹ đạo mới |
|---|---|---|
| Rung thẳng | 43/50, +2,44 dB (thấp nhất +1,17) | 29/60, +2,46 dB (thấp nhất +0,90) |
| Rung tay gần thẳng | 33/40, +1,79 dB (thấp nhất +0,16) | 21/48, +1,62 dB (thấp nhất −0,16) |
| Rung tay cong nhiều | 1/40, −0,65 dB | 10/48, +0,81 dB (thấp nhất −0,82) |
| Không rung (nét hoặc mờ đều) | 0/40 | 0/48 |

**Đọc kết quả.** Cột phải mới là con số đáng tin, vì ngưỡng được chọn khi đã nhìn cột trái. Tool gần như không khử nhầm, nhưng bỏ sót nhiều. Với rung thẳng, 5 ảnh chụp nhiều chi tiết được nhận ra 25/25; 6 ảnh ít chi tiết, nền phẳng hoặc vốn đã mềm (tế bào, mặt trăng, võng mạc, chữ, bảng màu, đồng hồ) chỉ được 1/30.

Bảng trên đo trước khi có điều kiện thứ ba. Trên 1.340 ảnh cắt ngẫu nhiên không bị rung (67 ảnh gốc; sạch, JPEG, mờ đều, nhiễu nhẹ), điều kiện này giảm số lần nhận nhầm từ 8 xuống 3. Đổi lại, nó bỏ 12 trong 169 ảnh rung mà quy tắc cũ nhận ra.

**Khử thử rồi mới tin** (`motion.echo`, `recommendations._repair_fits`). Một ảnh chân dung đêm qua đủ ba điều kiện (14 px, độ khớp 0,81) nhưng khử rung làm rạn cả khuôn mặt, ở mọi độ dài và độ mạnh đã thử. Có thể đèn flash đã giữ một hình nét chồng lên hình rung. Vệt rung thẳng biến mỗi cạnh thành một dốc: độ dốc ở đầu vệt lặp lại với dấu ngược ở cuối vệt. Vì vậy độ dốc dọc theo vệt, so với chính nó cách một độ dài vệt, có tương quan âm. Tool khử thử vùng giữa ảnh (tối đa 1024 px) và chỉ tin khi tương quan sau khử từ −0,10 trở xuống. Ảnh nói trên cho +0,02.

Ngưỡng chọn trên 14 ảnh, kiểm tra trên 15 ảnh khác. Các ca qua ba điều kiện đầu, gồm rung thẳng, rung kèm làm nét và rung lẫn hình nét:

| | Khử rung | Kém đi trên 0,1 dB | Tổng thay đổi PSNR |
|---|---|---|---|
| Ba điều kiện | 340 | 46 | +511 dB |
| Bốn điều kiện | 250 | 10 | +500 dB |

Đổi lại, 34 trong 228 ca rung thật của nhóm kiểm tra bị bỏ thêm. Trên 21 ảnh thật của người dùng, tool không còn khử rung ảnh nào. Rung lẫn khoảng 10–15% hình nét đôi khi vẫn lọt qua.

**Giới hạn.** Chỉ mô hình hóa một đoạn thẳng, giống nhau trên toàn ảnh. Rung cong, vật chuyển động riêng hoặc máy xoay không khớp giả thiết này. Với `clock_motion.png` của scikit-image, một ảnh đã nhòe sẵn, tool đo được 20 px theo góc 178° nhưng độ khớp 0,798 nên Tự động không khử; khử bằng tay làm rõ viền đồng hồ nhưng để lại vòng bóng.

## 8. Video Super Resolution

**Khác gì phóng từng ảnh.** Phóng riêng từng khung thì mạng đoán chi tiết hơi khác nhau ở mỗi khung, nên video nhấp nháy. Video SR dùng thêm các khung lân cận: cùng một vật xuất hiện nhiều lần, chỉ lệch đi do chuyển động và nhiễu. Đây là ý tưởng của SR đa khung cổ điển ([Farsiu và cộng sự, 2004](https://doi.org/10.1109/TIP.2004.834669)).

**Cách làm** (`video_sr.py`), với mỗi khung *t*:
1. Phóng khung bằng Real-ESRGAN general-x4v3 rồi trộn với bicubic theo Độ mạnh. Đây là mạng của tab Ảnh.
2. Tính luồng quang học (optical flow) từ khung *t* tới các khung *t*±1, *t*±2 trên ảnh gốc nhỏ, bằng DIS ([Kroeger và cộng sự, 2016](https://doi.org/10.1007/978-3-319-46493-0_29)).
3. Kéo bốn khung lân cận đã phóng về đúng vị trí của khung *t*.
4. Lấy trung bình có trọng số w = exp(−(d/12)² − m·(s/3)²), với d là độ lệch giữa khung đã căn và khung *t*. Chỗ bị che, căn sai hoặc chuyển cảnh có d lớn nên gần như không góp vào, tránh bóng ma. Phần s bắt những chi tiết mờ mà d bỏ qua: hiệu *có dấu* của hai khung được làm mờ, nên nhiễu tự triệt tiêu còn một vạch bị mất vẫn lộ ra; mức s thường gặp trong khung được coi là nhiễu và trừ đi. Hệ số m tăng từ 0 ở chỗ đứng yên tới 1 ở chỗ dịch từ 8 điểm ảnh mỗi khung, nên luật chặt hơn này chỉ có tác dụng nơi hình lướt nhanh.

Đây là **mạng SR ảnh kết hợp ghép khung cổ điển**, không phải mạng Video SR học từ đầu đến cuối như [BasicVSR (Chan và cộng sự, 2021)](https://doi.org/10.1109/CVPR46437.2021.00491). Chọn cách này vì nó chạy được trên GPU tích hợp và từng bước đều giải thích được.

**Chọn thiết kế** trên 3 clip riêng: ghép khung *trước* khi đưa vào mạng, dùng 7 khung, hoặc trộn đệ quy với kết quả trước đó đều kém hơn hoặc không tốt hơn cách trên.

**Bộ chạy mô hình** (`engine.py`). Cả bốn mạng của hai tab chạy bằng OpenVINO, trên GPU Intel nếu có, thay cho OpenCV DNN. Đo trên Core Ultra 7 155H và Intel Arc:

| | OpenCV | OpenVINO, GPU | OpenVINO, chỉ CPU |
|---|---|---|---|
| Phục hồi AI 1×, giây/MP | 19,5 | 0,9–1,4 | 5,4 |
| Phóng AI ×2, giây/MP vào | 19,5 | 1,9 | 5,8 |
| Khử nhiễu FFDNet, giây/MP | 2,1 | 0,3 | 1,0 |
| Giảm nén DnCNN-3, giây/MP | 9,7 | 0,7 | 2,7 |
| Video ×2 ghép khung 640×360, giây/khung | 0,44 (GPU) | 0,20 | 0,86 |

Riêng Phục hồi AI 1× tính ở 16 bit trên GPU; các mạng ảnh còn lại (Phóng AI, Chữ & tài liệu, Khử nhiễu AI, Giảm nén AI, Khuôn mặt AI) giữ 32 bit: ở 32 bit, so với OpenCV chỉ khoảng 0,01% giá trị điểm ảnh khác đi, hầu hết 1 mức xám, nhiều nhất 2. Video tính ở 16 bit, nhanh gấp đôi, lệch trung bình khoảng 0,3 mức xám và PSNR đổi không quá 0,01 dB. Với video, GPU chạy mạng cho khung kế tiếp trong lúc CPU ghép khung hiện tại. Mỗi mô hình được đối chiếu với CPU khi chuẩn bị cho GPU; lệch quá 5% thì tự chuyển sang CPU.

**Vì sao chỉ Phục hồi AI 1× dùng 16 bit (đo 2026-12-30).** Thử ép 16 bit trên Intel Arc với bộ mẫu chung (`evaluate_all.py`) và 34 ảnh thật cộng 5 ca bắt buộc (ảnh nét, đêm có đèn, nhiều hạt, nén mạnh, trang chữ). Phục hồi AI 1× giảm thời gian ảnh 12 MP từ 18,8 xuống 10,6 giây (−44%, ~0,9 giây/MP) ở mức khử nhiễu 100% và từ 24,4 xuống 16,7 giây (−32%, ~1,4 giây/MP) ở mức 25%; ở mức khử nhiễu 100%, độ mạnh 55% lệch tối đa 3 mức xám (mức 99,9% không quá 1) và 100% tối đa 6, còn ở mức khử nhiễu 25% lệch tối đa 4 mức xám ở 55% (mức 99,9% không quá 1) và tối đa 7 ở 100%; trên bộ mẫu chung, nhánh khử nhiễu 100% tệ nhất −0,005 dB, nhánh dưới 100% chỉ có một dòng vượt 0,02 dB là biểu đồ sạch (`chart/clean`, mức 25%, −0,022 dB, SSIM −0,00006), và kết quả Tự động trên 34 ảnh thật không đổi (vì bước dò hạt của `superres` vẫn chạy 32 bit). Khi chạy nối tiếp Phục hồi AI rồi Phóng AI trên cùng ảnh 4 MP ở mức 25%, RAM đỉnh tăng từ 500 lên 598 MB (bộ nhớ GPU 108 lên 178 MB) vì bản 16 bit và 32 bit giữ hai mục riêng trong bộ nhớ đệm. Các mạng ảnh khác không đạt nên giữ 32 bit: Phóng AI và Chữ & tài liệu ×2 ở độ mạnh 55% lệch tới 6 mức xám (và tới 8 mức xám ở mức khử 25%), ở 100% tới 10 mức xám, Chữ & tài liệu giảm 0,038 dB trên biểu đồ; Khử nhiễu AI (FFDNet) giảm tới 0,132 dB và lệch mức 99,9% tới 4 (tối đa 7); Giảm nén AI (DnCNN-3) giảm tới 0,153 dB và lệch tối đa 13 mức xám; Khuôn mặt AI giữ 32 bit theo mục 19.

**Chia khung thành dải để giảm RAM cho video (`FrameNet` trong `video_sr.py`, đo 2026-12-30, bảng dưới đo lại 2026-12-31).** Chạy cả khung 1080p qua Real-ESRGAN cần gần 1 GB bộ nhớ GPU và hơn 400 MB cho mảng đầu ra 48 kênh. Thay vì chạy nguyên khung, `FrameNet.upscale()` vẫn phản chiếu viền `_PAD = 8` px cho cả khung trước rồi mới cắt theo **cạnh dài** thành `n = ceil(cạnh dài / 640)` dải (`_PART = 640`; khung có cạnh dài tới 640 px như 640×360 chạy nguyên khung như cũ). Mỗi dải có lõi `ceil(cạnh dài / n)` làm tròn lên bội số của 8; khối đưa vào mạng dài `lõi + 2 × 34` px (`_HALO = 34`, đúng tầm nhìn 34 lớp 3×3 của Real-ESRGAN), lấy từ `min(max(đầu lõi + 8 − 34, 0), cạnh dài + 16 − độ dài khối)` nên mọi dải dùng chung đúng một mô hình đã biên dịch và không thêm viền lạ ở mép khung. `interpolate()` tính một lần cho cả khung, rồi `blend()` trộn và ghi từng dải vào đúng chỗ mà không giữ mảng 48 kênh của cả khung.

Đo cả lượt `upscale_clip` trên mã đã tích hợp, so với mã ngay trước đó (`vsr_fusion`, độ mạnh 50%, clip ngắn ghép từ ảnh mẫu trong `examples/`, GPU Intel Arc, cắm sạc; trên GPU tích hợp này bộ nhớ GPU nằm sẵn trong bộ nhớ cam kết của tiến trình nên không cộng hai số):

| Khung | Cách chạy | ms mỗi khung | Tăng RAM cam kết của tiến trình | GPU OpenVINO | Lệch so với nguyên khung |
|---|---|---:|---:|---:|---|
| 1280 × 720, ×2 | Nguyên khung | 989 | 1.256–1.334 MB | 427 MB | — |
| 1280 × 720, ×2 | **2 dải** | **1.072 (+8%)** | **870–887 MB (khoảng −420)** | **235–241 MB** | **0 ở mọi điểm** |
| 1920 × 1080, ×2 | Nguyên khung | 2.147–2.390 | 2.122–2.124 MB | 971 MB | — |
| 1920 × 1080, ×2 | **3 dải** | **2.283–2.316** | **1.202–1.211 MB (khoảng −920)** | **348–357 MB** | **0 ở mọi điểm** |
| 1080 × 1920, ×2 | Nguyên khung | 2.174 | 2.127 MB | 971 MB | — |
| 1080 × 1920, ×2 | **3 dải** | **2.282** | **1.196 MB (−931)** | **357 MB** | **0 ở mọi điểm** |
| 960 × 540, ×4 | Nguyên khung | 1.016 | 1.224 MB | 244 MB | — |
| 960 × 540, ×4 | **2 dải** | **988** | **939 MB (−285)** | **138 MB** | **0 ở mọi điểm** |

Thời gian ở 720p là trung vị của 5 cặp chạy xen kẽ, cặp nào chia dải cũng chậm hơn, từ 1% đến 16%; lần đo đầu chỉ có 2 lượt nên từng cho kết quả ngược (nhanh hơn 6%). Các cỡ còn lại mới có 1–2 lượt mỗi bên, chênh lệch thời gian nằm trong mức dao động giữa các lượt nên chỉ để tham khảo. Mức RAM giảm được ở 1080p gần với bản thử trước khi tích hợp (946 MB khung ngang, 884 MB khung dọc).

*Hai hướng đã đo và chưa dùng:* (1) Chia khung thành **ô vuông 512 hoặc 640 px có viền 34 px ở cả bốn phía** bị loại: dù không lộ đường nối (`max = 0`), ở 1920 × 1080 cách này phải tính thêm **42% đến 90%** điểm ảnh (6 ô 708×708 = 3,01 MP hoặc 12 ô 580×580 = 4,04 MP so với 2,12 MP nguyên khung), vượt xa ngưỡng chậm tối đa 15%. (2) **Xóa mô hình video khỏi `engine._prepared` sau mỗi lần chạy** hiện chưa làm: ở bản nguyên khung việc này trả lại 449 MB (720p) đến 984 MB (1080p) sau khoảng 9 giây, nhưng sau khi chia dải phần mô hình giữ lại chỉ còn khoảng **240–350 MB**, nên chưa cần đánh đổi độ trễ biên dịch lại (~0,9–1,8 giây) ở lượt chạy kế tiếp.

**Cách đo** (`video_bench.py`). Làm mờ clip nét, thu nhỏ, thêm nhiễu σ = 3, nén H.264 CRF 26, phóng lại rồi so với bản nét. Ngoài PSNR và SSIM còn đo **nhấp nháy**: lấy sai số độ sáng của từng khung, bù chuyển động, rồi tính mức thay đổi trung bình giữa hai khung liên tiếp, theo mức xám (thấp hơn là tốt hơn). Cách bù chuyển động này gần với phép đo độ ổn định của [Lai và cộng sự, 2018](https://doi.org/10.1007/978-3-030-01267-0_11), nhưng đo trên sai số nên không thưởng cho video chỉ đơn giản là mờ đều.

**Kết quả** trên 5 clip không dùng khi chọn thiết kế, mỗi clip 16 khung:

| | ×2 PSNR | ×2 SSIM | ×2 nhấp nháy | ×4 PSNR | ×4 SSIM | ×4 nhấp nháy |
|---|---|---|---|---|---|---|
| Bicubic | 25,64 | 0,8258 | 3,48 | 22,03 | 0,6549 | 3,97 |
| AI từng khung 50% | 26,82 | 0,8558 | 3,61 | 22,71 | 0,7041 | 4,67 |
| **AI ghép khung 50%** | **27,00** | **0,8599** | **2,93** | **22,81** | **0,7079** | **3,53** |
| AI từng khung 100% | 25,27 | 0,8425 | 4,22 | 21,75 | 0,6951 | 6,02 |
| AI ghép khung 100% | 25,61 | 0,8492 | 3,27 | 22,11 | 0,7050 | 4,15 |

**Đọc kết quả.** Ở 50%, ghép khung giảm nhấp nháy 19% với ×2 và 24% với ×4 so với phóng từng khung, và tốt hơn trên cả 5 clip. PSNR chỉ tăng 0,1–0,2 dB: lợi ích chính của ghép khung là **độ ổn định theo thời gian**, không phải độ nét từng khung. Ở 100%, AI từng khung có PSNR thấp hơn bicubic ở cả ×2 và ×4 vì mạng vẽ thêm chi tiết không trùng bản gốc, giống mục 5; ghép khung kéo lại được một phần.

**Trên 4 clip điện thoại thật** (1280×720, 30 fps, khoảng 2 Mb/s, đã nén qua ứng dụng chat). Sáu đoạn được thu nhỏ rồi phóng ×2 lại ở 50%, với luật chỉ có d: ghép khung hơn bicubic 0,8–1,8 dB, và nhấp nháy ít hơn AI từng khung 14–19%. Phép thử này làm lộ một lỗi: trên bề mặt trơn lướt nhanh, luồng quang học không có gì để bám, nên vạch nối mờ trên một đường ống bị trung bình mất. Thành phần m·(s/3)² ở bước 4 được thêm để sửa lỗi này:

| | Chi tiết mờ giữ lại, nơi mất nhiều nhất | PSNR | Nhấp nháy |
|---|---|---|---|
| 6 đoạn dùng khi chọn luật | 84% → **90%** | 30,49 → 30,48 | 2,53 → 2,57 |
| 6 đoạn khác của 4 clip đó | 89% → **93%** | 29,61 → 29,62 | 2,33 → 2,34 |
| 6 đoạn khác, nhiễu σ = 10 | không đo riêng | 29,49 → 29,50 | 2,46 → 2,49 |
| 6 đoạn khác, ×4 | 89% → **94%** | 25,44 → 25,44 | 2,54 → 2,56 |

"Chi tiết mờ giữ lại" so độ tương phản của chi tiết mờ sau khi ghép với AI từng khung, lấy ở 2% vùng kém nhất. Đoạn nặng nhất tăng từ 65% lên 89%. Cái giá nằm ở chỗ lướt nhanh: so với AI từng khung, chi tiết ở đó rung ít hơn 17–21% thay vì 27–30%; chỗ chậm gần như không đổi. Cách đơn giản hơn, hạ ngưỡng 12 xuống 6 cho cả khung, chỉ đưa đoạn nặng nhất lên 78%. Các bảng khác trong mục 8 được đo trước khi thêm s; trên clip mẫu của tool, luật mới đổi PSNR không quá 0,003 dB.

**Giới hạn.** Cả 8 clip mô phỏng đều dựng từ ảnh tĩnh, với rung tay và một vật di chuyển được mô phỏng. Bốn clip thật cùng cỡ và cùng kiểu nén, chưa có clip quay đêm hay tệp gốc từ máy. Ghép khung không khử được nhòe chuyển động. Mới thử trên GPU Intel Arc, chưa thử NVIDIA hay AMD.

### Đoạn dài

Giới hạn mỗi lần chạy là 10 phút. Các khung được đọc, xử lý và ghi lần lượt nên RAM gần như không tăng theo độ dài. Đo với clip dựng sẵn:

| Clip, việc làm | Số khung | Thời gian | RAM cao nhất |
|---|---|---|---|
| 320×180, ×2 AI ghép khung, 10 giây | 300 | 18 giây (ước tính 19) | 316 MB |
| 320×180, ×2 AI ghép khung, 100 giây | 3000 | 175 giây (ước tính 175) | 320 MB |
| 320×180, ×2 bicubic và khử nhấp nháy, 10 phút | 17 982 | 155 giây | 182 MB |

Clip 10 phút có một chớp sáng kèm tiếng bíp mỗi 10 giây. Ở giây 590, hình và tiếng trong kết quả lệch nhau 0,02 giây, bằng bản gốc, nên tiếng không trôi dần khỏi hình.

Thứ tăng theo độ dài là **thời gian** và **ổ đĩa**. Bản sao đoạn gốc tốn khoảng 0,25 bit cho mỗi điểm ảnh của mỗi khung, kết quả khoảng 0,2 bit (đo trên clip mẫu); tool tính dư một chút (0,3 và 0,2) rồi cộng thêm 1 GB để kiểm tra ổ đĩa trước khi chạy, và kiểm tra lại sau mỗi 100 khung. Video nhiều hạt có thể tốn hơn.

**Ước tính thời gian** là tổng của thời gian chuẩn bị (2 giây), phần mạng tính theo số điểm ảnh vào, và phần trộn, ghép, ghi tệp tính theo số điểm ảnh ra. Trước đây tool coi mạng và phần ghép chạy song song nên chỉ tính phần chậm hơn; thực tế chúng giành nhau bộ nhớ và điện, nên gần với tổng hơn, và ước tính cũ thiếu khoảng 1/4 ở clip lớn. Công thức mới lệch từ −14% đến +25% ở 12 lần chạy AI dùng để chỉnh hệ số, và từ +4% đến +19% ở 3 đoạn clip thật chạy sau đó. Cùng một việc có thể nhanh chậm khác nhau khoảng 25% tùy máy nóng hay nguội.

**Chưa đo:** clip quay thật dài nhiều phút, và AI ghép khung chạy đủ 10 phút.

### Khử nhấp nháy ánh sáng

**Vấn đề.** Đây là nhấp nháy của *ánh sáng*, khác với chi tiết rung do AI ở trên. Đèn dùng điện 50 Hz sáng tối 100 lần mỗi giây. Cảm biến điện thoại đọc từng hàng một, nên mỗi hàng bắt một thời điểm khác nhau và hình có sọc sáng tối chạy dọc. Ở 30 fps, mẫu sọc lặp lại sau 3 khung; ở 24 fps là 6 khung. Phim tua nhanh và phim cũ thì cả khung sáng tối thất thường.

**Cách làm** (`deflicker.py`), đọc video hai lượt. Lượt đầu, trên bản thu nhỏ cạnh dài 160 px:
1. Tính luồng quang học giữa hai khung liền nhau trên ảnh đã bỏ phần sáng mượt, để sọc sáng không bị hiểu nhầm là chuyển động.
2. Tại các điểm khớp nhau, lấy log(khung sau / khung trước). Trung vị của cả ảnh cho biết khung sáng lên bao nhiêu; trung vị từng hàng cho biết sọc; trung vị từng ô của lưới 6×6 cho biết vùng nào sáng lên khác phần còn lại. Hàng hoặc ô có tỉ số phân tán mạnh, thường do vật đi ngang, được tin ít hơn. Sọc và ô chỉ được dùng khi đủ rõ (trên 1% và 0,6%).
3. Cộng dồn các thay đổi này thành đường sáng theo thời gian của từng hàng, từng ô, rồi làm mượt bằng hồi quy tuyến tính cục bộ với cửa sổ Gauss σ = 5 khung (ý tưởng của [Cleveland, 1979](https://doi.org/10.1080/01621459.1979.10481038)).

Lượt hai nhân mỗi hàng, mỗi ô, mỗi kênh màu với exp(đường mượt − đường gốc). Điểm từ mức 245 trở lên được làm tối ít dần, vì chỗ đã cháy trắng không mang thông tin về đèn. Sọc có thể nằm ngang hoặc dọc tùy máy quay ngang hay đứng; công cụ chọn hướng có sọc rõ hơn. Bước này chạy **trước** khi phóng, vì ghép khung cần độ sáng ổn định để tìm chuyển động.

**Chỗ không được làm mượt.** Video được tách đoạn ở nơi chuyển cảnh (độ giống nhau sau khi căn dưới 0,35; khi thử, chuyển cảnh cho tối đa 0,23 và cùng cảnh tối thiểu 0,58) và ở nơi đèn bật tắt (độ sáng đổi hẳn trên 0,2 theo log, và bước nhảy đó lớn gấp đôi mọi bước nhảy gần đấy). Đoạn sáng dần được giữ nhờ hồi quy theo đường thẳng.

**Đã thử và bỏ:** Scale-Time Equalization ([Delon, 2006](https://doi.org/10.1109/TIP.2005.860328)), bản tự viết lại, làm mượt histogram của từng khung theo thời gian. Cách này không cần biết chuyển động nhưng nhầm vật đi ngang với ánh sáng đổi, và không xử lý được sọc.

**Kết quả** trên 12 cảnh không dùng khi chọn tham số. Mỗi cảnh có 3 kiểu chuyển động (cầm tay, lia máy, vật lớn đi ngang), 60 khung 320×192, 30 fps, nhiễu σ = 2, nén H.264 CRF 23. Nhấp nháy đo như ở trên:

| Loại lỗi (36 clip mỗi dòng) | PSNR trước | Scale-Time Equalization | **Cách đang dùng** | Nhấp nháy trước → sau |
|---|---|---|---|---|
| Phơi sáng nhảy ngẫu nhiên | 30,31 | 33,44 | **34,23** | 8,97 → 1,84 |
| Đèn 50 Hz, có sọc | 27,90 | 28,25 | **33,26** | 11,90 → 3,13 |
| Phim cũ, đổi cả độ tương phản | 29,74 | 33,35 | **33,59** | 9,82 → 2,41 |
| Một đèn nháy ở góc hình | 33,33 | 33,49 | **35,36** | 4,21 → 1,81 |
| Không nhấp nháy | 37,31 | 36,04 | **37,30** | 1,04 → 1,05 |

**Đọc kết quả.** 142/144 clip nhấp nháy có PSNR cao hơn trước khi xử lý; hai clip kém đi đều thuộc loại đèn ở góc, nhiều nhất 0,43 dB. Trên 36 clip ổn định, PSNR giảm nhiều nhất 0,06 dB; Scale-Time Equalization giảm tới 7,3 dB khi có vật lớn đi ngang. Với phim cũ, nhấp nháy còn lại nhiều hơn Scale-Time Equalization (2,41 so với 1,86), vì cách đang dùng chỉ chỉnh độ sáng, không chỉnh độ tương phản.

**Kết hợp với phóng ×2** (8 clip dưới đèn nhấp nháy, AI ghép khung 50%): bật khử nhấp nháy tăng PSNR từ 28,25 lên 31,88 dB và giảm nhấp nháy từ 8,26 xuống 1,95.

**Thử trên video thật** lấy từ mạng. Không có bản chuẩn để tính PSNR, nên chỉ đo *độ sáng nhảy*: bám theo chuyển động từ khung này sang khung kế, lấy phần sáng tối mượt còn chênh, tính trung bình theo mức xám. Phép đo dùng luồng quang học riêng, tính trên ảnh lớn hơn.

| Video | Vai trò | Độ sáng nhảy trước → sau |
|---|---|---|
| [Đèn trong nhà chập chờn do biến áp](https://commons.wikimedia.org/wiki/File:Residential_power_transformer_causing_whole_house_flickering,_pulsating_lights.webm) (TomStonehunter, CC BY-SA 4.0) | dùng khi sửa | 4,10 → **0,73** (−82%) |
| Phim cũ [Winter Scenes in Holland](https://github.com/ChenyangLEI/All-In-One-Deflicker) (tệp thử của All-In-One-Deflicker) | dùng khi sửa | 3,73 → **1,26** (−66%) |
| [Đèn giảng đường, phơi sáng ngắn](https://commons.wikimedia.org/wiki/File:Lichtflimmern,_je_nach_Belichtungszeit_20240823_C0997.webm) (PantheraLeo1359531, CC BY 4.0) | dùng khi sửa | 0,73 → **0,42** (−42%) |
| [A Railway Collision, 1900](https://commons.wikimedia.org/wiki/File:A_Railway_Collision_(1900)_-_yt.webm) (phạm vi công cộng) | **chỉ để kiểm tra** | 3,60 → **1,22** (−66%) |
| [How Bridget Made the Fire, 1900](https://commons.wikimedia.org/wiki/File:How_Bridget_Made_the_Fire_(1900).webm) (phạm vi công cộng) | **chỉ để kiểm tra** | 3,09 → **1,30** (−58%) |
| [Davey Jones' Locker, 1900](https://commons.wikimedia.org/wiki/File:Davey_Jones%27_Locker_(1900).webm) (phạm vi công cộng) | **chỉ để kiểm tra** | 3,16 → **1,80** (−43%) |

Sáu đoạn tua nhanh đã được tác giả làm mượt sẵn, lấy từ [Sveti Jost](https://commons.wikimedia.org/wiki/File:Sveti_Jost_Time_Lapse_1.webm), [DC In Motion](https://commons.wikimedia.org/wiki/File:DC_In_Motion_1.webm) và [Time-Lapsing thru Europe](https://commons.wikimedia.org/wiki/File:Time-Lapsing_thru_Europe.webm), không đoạn nào nháy hơn trước quá 0,01 mức.

Video thật đã làm lộ hai điểm yếu mà mô phỏng không cho thấy, và cả hai đã được sửa: ánh sáng nháy khác nhau giữa các vùng (bản đầu chỉ có một mức chỉnh cho mỗi hàng, để sót 1,96 ở clip đầu và 2,81 ở clip thứ hai), và cú nháy mạnh của phim cũ bị nhầm là đèn vừa tắt.

**Giới hạn.** Ba clip thật giữ lại để kiểm tra đều là phim cũ; hai clip quay dưới đèn thật đều đã dùng khi sửa. Clip giảng đường gần như chỉ quay các bóng đèn trên nền đen, nên sọc chạy qua cảnh bình thường vẫn chỉ được kiểm tra bằng mô phỏng. Sọc **đứng yên** không được khử: [clip đèn trồng cây](https://commons.wikimedia.org/wiki/File:RollingShutterGrowLight.webm) (Justin Ormont, CC BY-SA 4.0) có đèn nháy 120 lần mỗi giây quay ở 30 fps, nên sọc nằm yên một chỗ và công cụ coi là một phần của cảnh. Ở lưới điện 50 Hz, điều này xảy ra khi quay 25 hoặc 50 fps. Lưới 6×6 không bám được vùng sáng nhỏ hơn một ô. Video **vốn không nhấp nháy** có thể bị chỉnh sai nếu cảnh toàn mảng màu mịn, ít chi tiết: trong 8 cảnh dùng khi chọn tham số, một cảnh như vậy (`img20`, hình nền của Windows) giảm 1,8 dB khi lia máy và 2,0 dB khi có vật lớn đi ngang; đo lại với vật khác và không nén thì giảm tới 3,7 dB. Bản đầu, chưa chỉnh theo vùng, giảm 1,4 và 0,2 dB ở hai clip đó. Bảy cảnh còn lại không đổi đáng kể. Vì vậy chỉ nên bật khi video thật sự nhấp nháy. Nhấp nháy chậm khó phân biệt với ánh sáng đổi thật nên chỉ giảm một phần: theo cửa sổ làm mượt, nhịp 15 khung còn 11%, nhịp 30 khung (1 giây ở 30 fps) còn 58%.

### Đã thử: RealBasicVSR

[RealBasicVSR (Chan và cộng sự, 2022)](https://arxiv.org/abs/2111.12704) là mạng Video SR học từ đầu đến cuối: làm sạch từng khung, rồi lan truyền đặc trưng xuôi và ngược theo thời gian. Mô hình (6,29 triệu tham số) được chuyển sang OpenVINO và chạy trên GPU Intel Arc; bản chuyển ở FP32 lệch mã gốc tối đa 2·10⁻⁵. Các số đo dưới đây dùng FP16. **Chưa đưa vào công cụ.**

Mỗi ô ghi PSNR / SSIM / nhấp nháy:

| Phép thử | AI ghép khung 50% (đang dùng) | RealBasicVSR 100% | RealBasicVSR 50% | RealBasicVSR 50% + ghép khung |
|---|---|---|---|---|
| 5 clip mô phỏng, ×2 | 27,00 / 0,860 / 2,93 | 25,73 / 0,835 / 4,22 | 26,86 / 0,853 / 3,49 | 26,99 / 0,857 / 2,90 |
| 5 clip mô phỏng, ×4 | 22,81 / 0,708 / 3,53 | 22,22 / 0,683 / 5,95 | 22,77 / 0,695 / 4,44 | 22,81 / 0,700 / 3,43 |
| 1 clip thật, ×2 | 25,06 / 0,796 / 5,18 | 24,49 / 0,782 / 6,11 | 25,07 / 0,791 / 5,57 | 25,09 / 0,794 / 5,14 |
| 1 clip thật, ×4 | 21,61 / 0,619 / 5,82 | 21,04 / 0,591 / 7,88 | 21,63 / 0,611 / 6,64 | 21,68 / 0,618 / 5,77 |

**Đọc kết quả.** Theo số đo, mạng này không hơn cách đang dùng; thêm bước ghép khung phía sau thì hai bên ngang nhau. Nhìn bằng mắt trên hai clip thật phóng ×4 từ kích thước gốc, nó nhiều chi tiết hơn: một clip có chữ nhỏ và tán lá rõ hơn, clip kia vừa rõ hơn vừa có gợn sóng bịa trên mảng tường. Tốc độ khoảng 1 giây mỗi khung 640×360, so với 0,6 giây của cách đang dùng ở ×4 khi đó (nay khoảng 0,4 giây).

**Giới hạn của phép thử.** Khung vào khi đo số chỉ từ 96×64 đến 320×176, nhỏ hơn video thường gặp. Hai clip thật là clip demo của chính tác giả RealBasicVSR, nên có thể thiên vị cho mạng này; bản dùng làm chuẩn của clip thật cũng không hoàn toàn nét.

## 9. Chỉnh theo vùng

**Cách làm.** Trang web giữ một mặt nạ xám cạnh dài tối đa 1024 px (0 = giữ nguyên, 255 = áp dụng hết) và gửi kèm ảnh. Máy chủ (`area.py`) phóng mặt nạ lên cỡ ảnh bằng nội suy tuyến tính rồi trộn: `ảnh ra = gốc + mặt_nạ × (kết quả − gốc)`. Đã thử phóng mặt nạ có bám cạnh (guided filter nhanh) trên 17 vùng của ảnh nền Windows: sai khác quanh mép cao hơn nội suy tuyến tính ở cả 9 cấu hình, nên không dùng.

**Chạm chọn** (`web/area.js`) dựa trên ý tưởng điểm điều khiển của Snapseed, tự viết lại: đổi ảnh sang OKLab, làm mịn nhẹ, lấy màu trung vị 7×7 quanh chỗ chạm, rồi chọn các điểm có màu gần đó trong bán kính, mờ dần ra ngoài. Độ sáng được tính nhẹ hơn sắc màu (0,6 so với 2,5) để phần sáng và phần tối của cùng một vật vẫn được chọn chung. Các trọng số này được chọn bằng mắt trên 10 chỗ chạm, chưa đo bằng bộ dữ liệu phân vùng.

**Chỉ chạy chỗ cần.** Các mạng AI và bước khử mờ bỏ qua những ô cách vùng chọn hơn 64 px (`runtime.only`). Kiểm tra trên cả 13 cách xử lý: trong vùng, kết quả trùng từng điểm ảnh với việc chạy cả ảnh rồi trộn; ngoài vùng, ảnh trùng từng điểm ảnh với ảnh gốc. Phục hồi AI trên ảnh 1,2 MP với một vùng nhỏ mất 0,6 giây thay vì 2,4 giây. Các bộ lọc cổ điển vẫn chạy cả ảnh nên không nhanh hơn.

**Giới hạn.** Chạm chọn không nhận ra vật thể. Tự động và Mức khử nhiễu Tự động đo trên cả ảnh, không riêng vùng chọn.

**Cắt vùng** (`crop.py`, `web/crop.js`). Trang chỉ gửi bốn tọa độ theo điểm ảnh của ảnh đã xoay đúng chiều; máy chủ cắt ngay sau khi giải mã, trước mọi phép đo. Vì vậy kết quả giống hệt khi đưa vào ảnh đã cắt sẵn (có test so từng điểm ảnh), và ảnh không bị nén lại lần nào. Ngoại lệ duy nhất là Tự động ở 1× với vùng tối, xem dưới đây.

*Tự động trên vùng cắt.* Thử 52 vùng 1200 × 900 px từ 13 ảnh gốc điện thoại: không vùng nào bị nhầm là rung. Khoảng một phần năm, đều là vùng hơi mềm, được chuyển sang Phục hồi AI ở 1×, vì ngưỡng độ mờ của ảnh nhỏ (0,8 px) chặt hơn ảnh trên 4 MP (1,1 px). Ở ảnh sân khấu 05, điều này từng chặn luôn bước nâng vùng tối.

*Vùng cắt tối.* Máy chủ báo cho Tự động biết cỡ ảnh gốc, và riêng quyết định nâng vùng tối dùng ngưỡng theo cỡ đó. Thử lại trên 62 vùng (thêm 10 vùng từ 5 ảnh qua Zalo trên 4 MP), đúng ba vùng đổi, đều từ Phục hồi AI sang Nâng vùng tối: hai vùng của ảnh 05 và một vùng có mặt người bị khuất nắng. Đã thử nới ngưỡng cho mọi bước nhưng bỏ: tám vùng không tối khi đó chuyển sang Ảnh điện thoại hoặc Chân dung, nhìn bằng mắt thì còn nhiều hạt hơn và chữ kém nét hơn Phục hồi AI. Sau khi bấm Chỉnh tiếp từ ảnh này, vùng cắt được coi như một ảnh nhỏ bình thường.

## 10. Hạt ảnh điện thoại và vết nén trong chế độ Tự động

**Vấn đề.** Trên 17 ảnh thật (JPEG, 2–5 MP), Tự động 1× chọn Giảm lỗi JPEG cho cả 17 và ảnh ra gần như y hệt ảnh vào. Có hai nguyên nhân:
- Phép đo cũ chỉ xét lưới 8 px **có đều không**, không xét bước nhảy **lớn bao nhiêu**. Gần như JPEG nào cũng có lưới.
- Phép đo hạt so các điểm ảnh sát nhau. Điện thoại đã làm mịn ảnh nên hạt còn lại to và yếu: hạt mô phỏng σ = 6 chỉ đọc thành 1,5.

**Đo hạt** (`_grain_level`). Chia ảnh thành ô 24 px, tính độ lệch chuẩn của chi tiết nhỏ trong từng ô, xếp ô theo 6 dải độ sáng rồi lấy 10% ô phẳng nhất của mỗi dải. Kết quả là giá trị nhỏ thứ hai trong các dải: vân chỉ có ở vài tông sáng, còn hạt có ở mọi tông. Một dải được phép sạch, vì điện thoại hay làm mịn hẳn bầu trời. Từ mức 1,2 trở lên thì ảnh được xét tiếp bằng cách thử ở mục 5.

**Độ mạnh.** FFDNet, 12 ảnh sạch thêm hạt, thay đổi PSNR trung vị (dB):

| Mức hạt đo được | 10% | 20% | 30% | 35% |
|---|---|---|---|---|
| 1,1 | **+1,09** | −0,17 | −1,85 | −2,61 |
| 1,5 | **+1,43** | +0,79 | −0,76 | −1,43 |
| 2,2 | +1,39 | **+2,68** | +1,97 | +1,42 |
| 2,9 | +1,05 | +2,97 | **+3,71** | +3,49 |

Độ mạnh tốt nhất vào khoảng một phần mười mức hạt. Quy tắc 20–35% rút ra từ bảng này không còn được dùng: Tự động 1× dùng cách thử dưới đây, còn Nâng vùng tối có cách đo riêng (mục 11).

**Cách đo hiện nay của Tự động 1×.** Trên ảnh gốc từ điện thoại, quy tắc trên sai cả hai chiều: khử 35% làm hạt ảnh hòa nhạc vón thành vân, còn khử 20% làm mất vân gỗ của ảnh iPhone 13 Pro Max vốn đã sạch. Vì vậy phép đo này chỉ còn dùng để loại nhanh ảnh không có hạt. Có hạt thật hay không, và khử bao nhiêu, do cách thử ở mục 5 ("Hạt vừa phải") quyết định. Trên 34 ảnh thật, 7 ảnh thay đổi: ba ảnh có hạt được khử mạnh hơn (47–66%), bốn ảnh gần sạch không còn bị khử.

**Vết nén** (`_blocks`). Phần trăm vị trí trên lưới 8 px có bước nhảy từ 5 mức xám giữa hai bên phẳng, trừ đi mức thường gặp ở các vị trí khác. 17 ảnh thật đạt 0,3–9,4; JPEG Q30 thường dưới 10; phần lớn JPEG từ Q20 trở xuống trên 14. Ngưỡng là 12.

**Cách xử lý khi vượt ngưỡng.** Trước đây là Giảm lỗi JPEG cổ điển ở 50%, giờ là Giảm nén AI (DnCNN-3) ở 80%. Đo trên 28 ảnh nén Q10, Q15 và Q20, lấy 75 ca vượt ngưỡng; thay đổi so với ảnh JPEG:

| Cách | PSNR trung bình | PSNR thấp nhất | SSIM trung bình |
|---|---|---|---|
| Cổ điển 50% | +0,27 dB | +0,11 dB | +0,012 |
| AI 50% | +1,29 dB | +0,59 dB | +0,027 |
| **AI 80%** | **+1,76 dB** | **+0,75 dB** | **+0,035** |
| AI 100% | +1,85 dB | +0,75 dB | +0,036 |

AI từ 50% trở lên hơn cách cổ điển ở cả 75 ca, cả PSNR lẫn SSIM. Mức 100% chỉ hơn 80% chưa tới 0,1 dB nên chọn 80%. Nhìn bằng mắt, cách cổ điển còn để lại ô vuông, AI xóa gần hết lưới trên độ sáng; bước khử ô vuông màu phía sau xóa tiếp khối màu vỡ trên Cr, Cb. Ảnh 12 MP mất khoảng 9,6 giây thay vì 0,5 giây.

**Khử ô vuông màu (`_calm_colour` trong `jpeg_ai.py`, đo 2026-12-30).** DnCNN-3 chỉ xử lý kênh sáng Y nên ảnh nén mạnh vẫn còn ô vuông màu trên Cr, Cb. Bước màu dùng chính kênh Y đã được DnCNN-3 làm sạch (dạng `float32`, trước khi trộn độ mạnh) để dẫn hướng bộ lọc giữ cạnh trên Cr và Cb (`r = 4`, tức cửa sổ 9×9 phủ trọn khối JPEG 8×8 mà vẫn nằm gọn trong `runtime.REACH = 64` px khi tô vùng; `eps = 0,0005`; giới hạn mức đổi tối đa `C = 10` mức xám mỗi điểm ảnh; trộn theo độ mạnh giống kênh Y). Để màu không bị lem ở biên giữa hai màu khác nhau nhưng cùng độ sáng (nơi Y phẳng nên bộ lọc dẫn hướng thường thoái hóa thành lọc hộp), bộ lọc thêm chốt chặn đo phần phương sai màu không được Y giải thích theo đường tuyến tính cục bộ: `w = 1 / (1 + (phần dư · (255/9)²)²)`, với ngưỡng phần dư `9` mức xám. Ảnh được chia dải 64 hàng (đọc dư 8 hàng mỗi phía để không lộ đường nối) và chạy trên 4 luồng; luồng chính gọi `runtime.step()` trước mỗi dải nên nút Dừng ăn ngay, và chỉ giữ nguyên RGB gốc ở điểm ảnh nào cả ba kênh Y, Cr, Cb đều không đổi.

*Bản không có chốt chặn đã bị loại:* khi thử `cv.ximgproc.guidedFilter` không chốt chặn (`r = 4, eps = 0,0005, C = 10`) trên 10 ảnh chọn tham số rồi kiểm tra độc lập trên 11 ảnh kiểm tra (60 ca JPEG Q10–Q30, 4:2:0 và 4:4:4 có `blockiness ≥ 12`, độ mạnh 80%) cùng 5 ca bắt buộc, PSNR màu trung bình tăng +1,17 dB nhưng bản này trượt ba tiêu chí: ca tệ nhất trên tập kiểm tra giảm −0,20 dB; hình dựng hai màu cùng độ sáng (JPEG) giảm tới −1,92 dB do lem màu qua biên; và lọc nguyên khung ảnh 12 MP mất thêm 1,73 giây cùng RAM đỉnh tăng +421 MB.

*Kết quả bản có chốt chặn* trên cùng 11 ảnh kiểm tra (60 ca `blockiness ≥ 12`, độ mạnh 80%, cắm sạc trên GPU Intel Arc), so với chỉ chạy DnCNN-3 trên Y (Cách 1); ΔE tính trong Lab số thực 32 bit:

| Cách | PSNR màu TB (so Cách 1) | Ca tệ nhất (60 ca) | ΔE TB (so Cách 1) | `|ΔPSNR Y|` max | Hai màu cùng Y (JPEG tệ nhất) | Chữ màu (JPEG tệ nhất) | Thêm ở 12 MP (RAM) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chỉ DnCNN-3 trên Y (Cách 1) | 38,95 dB (0,00) | — | 4,46 (0,00) | — | 0,00 dB | 0,00 dB | — (606 MB) |
| Thêm làm mờ Gauss Cr, Cb (`σ = 2`) | 39,64 dB (+0,69) | −0,18 dB | 4,20 (−0,26) | 0,009 dB | −4,96 dB | −1,78 dB | — |
| Guided Filter không chốt chặn *(loại)* | 40,12 dB (+1,17) | −0,20 dB | 4,03 (−0,42) | 0,004 dB | −1,92 dB | +0,54 dB | +1,73 s (+421 MB) |
| **Guided Filter có chốt chặn *(đang dùng)*** | **40,15 dB (+1,20)** | **+0,29 dB** | **4,04 (−0,42)** | **0,004 dB** | **+0,01 dB** | **+0,45 dB** | **+0,61 s (−0,2 MB)** |

Trên toàn bộ 88 ca của 11 ảnh kiểm tra (kể cả `blockiness < 12`), không ca nào giảm PSNR màu (trung bình +1,16 dB, tệ nhất +0,13 dB). Kiểm tra độc lập trên 14 ảnh khác chưa dùng khi chọn tham số: 82 ca từ 12 trở lên đạt trung bình +1,36 dB, tệ nhất +0,43 dB; 30 ca dưới 12 đạt trung bình +1,00 dB, tệ nhất +0,14 dB. Trên ảnh 12 MP, tổng thời gian `deblock_ai_rgb` tăng từ 9,04 lên 9,65 giây (+0,61 giây; riêng `_calm_colour` 0,64 giây), đỉnh RAM giữ ở 606 MB nhờ xử lý theo dải 64 hàng.

*Giới hạn của bước khử ô vuông màu:* nếu người dùng tự chọn Giảm nén AI cho ảnh chưa nén hoặc ảnh có nhiều hạt màu, bộ lọc vẫn làm mềm nhẹ sắc màu gốc (ảnh mẫu không nén còn 45,6 dB PSNR màu, ΔE tăng +1,03; trong `evaluate_all.py`, mẫu sạch `clean/detail` giảm 0,12 dB PSNR Y từ 46,45 xuống 46,33 dB do làm tròn 8 bit khi đổi YCrCb về RGB; ảnh có hạt màu σ = 15 không nén còn 37,9 dB). Trên hình dựng hai màu cùng độ sáng, việc cắt biên gam RGB làm PSNR Y giảm 0,3–1,5 dB (từ khoảng 50–56 dB). Trang chữ màu nén mạnh có PSNR tăng rõ nhưng nhìn bằng mắt cải thiện vừa phải. Chế độ Tự động chỉ gọi Giảm nén AI khi `blockiness ≥ 12`, nên ảnh sạch không đi vào đường này.

Ngưỡng 12 không đổi: 18 ảnh sạch được thử và các ảnh từ Q30 trở lên đều không vượt; 34 ảnh thật cao nhất 9,4 nên không ảnh nào đi đường này. Trang chữ nén nặng cũng chỉ đạt 0,1–3,7 nên không đi đường này; từ mục 18, chúng được khử theo độ bẩn của nền giấy.

**Kiểm tra** quy tắc 20–35% trên 28 ảnh, hạt mô phỏng rồi lưu JPEG Q95. PSNR chỉ tính các ảnh được chọn khử hạt:

| Hạt (độ to / σ) | Được chọn | PSNR trung bình | Thấp nhất | SSIM |
|---|---|---|---|---|
| 0,6 px / 3 | 24/28 | +3,73 | +1,05 | +0,067 |
| 0,6 px / 5 | 25/28 | +5,11 | +1,62 | +0,164 |
| 1 px / 3 | 19/28 | +1,74 | +0,28 | +0,040 |
| 1 px / 5 | 24/28 | +1,23 | +0,63 | +0,058 |
| 1 px / 8 | 25/28 | +1,23 | +0,73 | +0,087 |

Trên 17 ảnh thật, chỉ hai ảnh đêm có hạt được nhận là có hạt (mức khử 20%). Hai ảnh này cũng tối nên giờ đi qua Nâng vùng tối, chế độ tự khử hạt trước (mục 11).

**Giới hạn.** Ngưỡng được chọn trên chính phần lớn các ảnh này, và 17 ảnh thật đều có vẻ đã qua ứng dụng chat. Ảnh kín cỏ, sỏi vẫn bị coi là có hạt. Ảnh điện thoại và Chân dung ở độ mạnh mặc định chỉ đổi tối đa 4 mức xám trên 17 ảnh, nên ảnh không có lỗi rõ vẫn ra gần như cũ.

## 11. Nâng vùng tối

**Vấn đề.** Mặt tối là lỗi dễ thấy nhất trên 17 ảnh thật, mà không chế độ nào sửa được: Ảnh điện thoại ở 100% chỉ tăng độ sáng mặt khoảng 5 mức.

**Cách làm** (`shadows.py`):
1. Tính độ sáng từng vùng bằng bộ lọc dẫn hướng ([He và cộng sự, 2013](https://doi.org/10.1109/TPAMI.2012.213)), bán kính 1/40 cạnh dài. Bộ lọc bám theo cạnh thật nên quanh người không có quầng sáng: cạnh gắt 60/220 chỉ lệch tối đa 5 mức. Bản đồ này tính ở kích thước gốc, không thu phóng ảnh.
2. Vùng dưới mức sáng 0,6 được nhân sáng theo hàm mũ. Hệ số về 1 ở vùng sáng và ở màu đen, để áo đen và trời đêm không bị xám.
3. Màu tăng chậm hơn độ sáng một chút, để da và đốm màu không bị gắt.
4. FFDNet khử hạt trước, vì làm sáng cũng làm hạt lộ rõ hơn. Mức khử được chọn riêng cho từng ảnh, xem "Khử hạt trước khi nâng" bên dưới.

**Khử hạt trước khi nâng** (`shadows.grain_step`). Hạt trong ảnh tối thường quá mờ để phép đo thông thường nhận ra, nhưng sau khi nhân sáng 2 lần thì thấy rõ. Ảnh sân khấu 05 là một ví dụ: hạt đo được chỉ 0,9 mức xám nên trước đây không được khử. Vì vậy tool đo trên **bản đã nâng sáng**:
1. Lấy bốn ô 320 px được nâng mạnh nhất, mỗi góc phần tư một ô (ảnh nhỏ thì lấy cả ảnh). Chỉ xét chỗ sáng lên ít nhất 1,2 lần.
2. Trong đó giữ 35% chỗ yên nhất, tức nơi FFDNet lấy đi ít nhất, và đo độ nhám trung vị sau khi nâng. Dùng trung bình thì vài chiếc lá hay cạnh gạch đủ kéo lệch kết quả: ảnh 05 có lúc bị coi là không có hạt.
3. Nếu khử 50% mà độ nhám còn dưới 40%, đó là hạt. Mức khử là chỗ đường này bắt đầu phẳng ra (như mục 5), nhân 1,1, tối đa 60%. Phần nhân thêm là để hạt vón cục không còn sót thành vệt.
4. Nếu không, phần lớn là vân thật, nên chỉ khử 10%. Mức này gỡ vết nén và gần như không mất chi tiết.
5. Ảnh vốn đã có hạt rõ (mục 5) thì khử ít nhất 20%, và dùng đủ mức của mục 5 khi hạt từ 2,75 mức xám.

*Kiểm tra* trên 9 ảnh không dùng khi chỉnh, giảm sáng 2 và 3 khẩu, thêm hạt và lưu JPEG Q90. Chuẩn so sánh là ảnh sạch được nâng sáng y như vậy. Mỗi ô ghi thay đổi PSNR trung bình và ca thấp nhất, so với nâng sáng mà không khử hạt:

| Hạt thêm vào | Trước đây | Bây giờ |
|---|---|---|
| Không thêm | −0,58 (−3,02) | **+0,50** (−1,09) |
| Nhẹ, σ = 1,5 | −0,10 (−1,97) | **+1,91** (+0,37) |
| Hạt màu, σ = 3 | +0,16 (−1,48) | **+2,05** (+0,36) |
| Hạt màu, σ = 5 | +2,48 (−0,04) | **+2,70** (+0,34) |
| Mịn, σ = 8 | +3,46 (−0,92) | **+3,86** (−0,92) |
| Hạt màu to, σ = 8 | +2,25 (0) | **+2,29** (+0,21) |

*Ảnh thật.* Tự động nâng sáng 6 trong 34 ảnh: ảnh 05 giờ được khử 49% (trước 0%), hai ảnh tối qua Zalo 28% và 37% (trước 20%), ảnh cây xăng đêm 19% (trước 0%), hai ảnh gần sạch 10% (trước 0%). Khi tự chọn chế độ này cho các ảnh đèn LED, tool chỉ khử tối đa 10%, nên đèn không bị xóa; ảnh hòa nhạc 04 thì được khử 60% trở lên vì có hạt thật.

*Độ mạnh dưới 55%.* Mức khử được đo trên bản nâng sáng đúng theo độ mạnh đang chọn, nên không giảm thêm lần nữa. Trước đây nó còn bị nhân với độ mạnh/55%. Trên 9 ảnh như trên, bỏ phép nhân này đưa mức lợi ở độ mạnh 25% từ +0,5–0,7 dB lên +2,0–2,5 dB với hạt nhẹ tới nặng, ca thấp nhất vẫn là +0,4 dB. Chỉ hạt rất nặng (σ = 8) có ca thấp nhất −0,5 đến −0,7 dB, đổi lại trung bình tăng thêm 0,5–2,4 dB.

*Thời gian.* Thêm khoảng 1–5 giây mỗi ảnh: 4,8 giây thay cho 1,1 giây với ảnh 6,7 MP. Hạt chỉ được đo một lần mỗi lượt chạy; Tự động bỏ qua phần đo chỉ để viết lời giải thích.

**Khi nào Tự động chọn.** Ảnh không bị mờ hay rung, và có một trong hai dấu hiệu:
- **Mặt tối:** trung vị vùng giữa mặt từ 95 trở xuống và 10% sáng nhất từ 125 trở xuống. Điều kiện thứ hai để da sẫm màu trong ánh sáng tốt không bị coi là tối, vì vẫn có chỗ bắt sáng. Độ mạnh 55%.
- **Cả ảnh thiếu sáng:** 3% sáng nhất không quá 130, trung vị không quá 110 và dưới một nửa ảnh là gần đen. Điều kiện cuối loại cảnh đèn đêm. Độ mạnh 65–90%.

Việc dò mặt giờ chạy trên cả ảnh (thu nhỏ còn 1200 px chỉ để dò) thay vì 720 px ở giữa.

**Kiểm tra.** 26 ảnh được giảm sáng như máy ảnh thu thiếu sáng, rồi so với bản gốc. PSNR chỉ tính ảnh được chọn:

| Thiếu sáng | Được chọn | PSNR trung bình | Thấp nhất | SSIM |
|---|---|---|---|---|
| 1 khẩu | 10/26 | +0,5 | −6,7 | −0,003 |
| 1,5 khẩu | 15/26 | +4,7 | +1,2 | +0,065 |
| 2 khẩu | 24/26 | +7,0 | +3,5 | +0,145 |
| 2 khẩu + hạt | 24/26 | +6,9 | +3,4 | +0,144 |
| 3 khẩu | 25/26 | +7,5 | +3,1 | +0,269 |

Khi không giảm sáng, 5/26 ảnh vẫn được chọn: ba ảnh có người và hai ảnh nền vải tối màu. Ảnh tệ nhất ở mức 1 khẩu là một trong hai ảnh vải đó: nó vốn đã tối nên bị làm sáng quá bản gốc.

Trên 17 ảnh thật, Tự động chọn chế độ này cho bốn ảnh (01, 02, 05, 06), đều có mặt tối, và để yên bốn cảnh đèn đêm.

**Giới hạn.** Ảnh nhỏ, nhiều vân mịn mà hạt lại rất nhẹ có thể bị khử hơi quá tay (tới khoảng −1 dB). Vùng tối nhiều vân vẫn còn ít vệt hạt. Không phân biệt được ảnh thiếu sáng với ảnh cố ý chụp tối không có vùng sáng. Ngưỡng mặt tối chọn từ bảy ảnh có người, chưa thử với nhiều tông da. Bộ dò mặt có lúc nhận nhầm tượng hoặc tòa nhà, và bỏ sót mặt nghiêng. Vùng đã đen hẳn không có gì để cứu.

## 12. Sáng & màu cho ảnh không có lỗi rõ

**Vấn đề.** 22 trong 34 ảnh thật không có lỗi rõ. Tự động trước đây chuyển chúng sang Chân dung hoặc Ảnh điện thoại ở 40–45%; với hai ảnh người dùng gửi, chỉ 0–3% điểm ảnh đổi đủ để mắt nhận ra.

**Cách làm** (`tone.py`), tính trong không gian màu Oklab để đổi sáng và độ đậm mà không lệch sắc:
1. *Đường cong sáng theo từng ảnh.* Kéo điểm tối nhất và sáng nhất ra gần hết dải, hai đầu chia nhau phần được kéo, dốc thêm tối đa 26% (18% ở mức 70%), rồi nâng điểm giữa. Mức nâng bằng 0 tại màu đen và điểm sáng nhất.
2. *Tương phản cục bộ* từ bộ lọc giữ cạnh, đổi thêm không quá 2% độ sáng.
3. *Màu.* Màu nhạt được tăng nhiều hơn màu đậm, da ít nhất. Màu vượt khả năng của màn hình thì giảm đậm, không đổi sắc.

**Chọn mức.** Người dùng xem bốn mức trên hai ảnh của mình và chọn mức 70%. Đây là lựa chọn bằng mắt: không có ảnh chuẩn nên không đo PSNR được.

**Thử trên 22 ảnh.** Công thức đầu tiên kéo điểm giữa của mọi ảnh về cùng độ sáng, nên làm hỏng ảnh đêm. Bảng ghi độ sáng trung bình L* (0–100):

| Ảnh | Gốc | Công thức đầu | Bản dùng |
|---|---|---|---|
| Đèn LED nhà thờ, trời đen (hai ảnh) | 9 và 11 | 28 và 30 | 11 và 14 |
| Nghĩa trang ban đêm | 17 | 32 | 17 |
| Phố đêm | 26 | 39 | 29 |
| Chân dung ban đêm | 37 | 47 | 44 |
| Bàn ăn (ảnh người dùng gửi) | 44 | 52 | 52 |

Bản dùng ngừng nâng điểm giữa khi nó tối hơn 0,30 (thang 0–1 của Oklab), nâng đủ từ 0,50, và nâng ít dần khi ảnh đã sáng. Vùng gần đen không được tăng màu hay tương phản, để hạt và đốm màu không nổi lên. 12 ảnh còn lại vẫn đi đúng hướng cũ.

**Hạt ở vùng tối** (`_QUIET`, `_DARK`). Đường cong dốc lên và tương phản cục bộ cùng khuếch đại hạt có sẵn. Giờ chi tiết yếu hơn 0,02 (thang Oklab) ở chỗ tối được nâng sáng theo nền mà không tăng biên độ; chi tiết mạnh hơn vẫn được tăng phần vượt quá. Quy tắc áp dụng đủ dưới độ sáng 0,45 và tắt hẳn từ 0,65. Thử trên 14 ảnh làm tối 0,7 khẩu, thêm hạt kiểu điện thoại rồi lưu JPEG Q92:

| Cách | Hạt chỗ tối, σ = 1,5 | Hạt chỗ tối, σ = 3 | Sáng thêm (L*) | PSNR so với bản sạch, σ = 3 |
|---|---|---|---|---|
| Trước đây | ×1,48 | ×1,46 | +8,6 | 34,70 |
| Giảm độ mạnh còn 50% | ×1,34 | ×1,33 | +6,2 | 29,67 |
| **Giữ yên chi tiết yếu** | **×1,13** | **×1,17** | **+8,7** | **35,20** |

Giảm độ mạnh bị bỏ vì làm xỉn cả ảnh mà hạt vẫn nổi. Trên tám ảnh thật, hạt ở chỗ tối (L* 12–25) trước tăng 13–69%, nay 2–13%. Hai ảnh người dùng đã duyệt chỉ lệch trung bình 0,8 và 0,2 mức xám so với trước, độ sáng gần như nguyên.

**Giới hạn.** Hạt sẵn có vẫn rõ hơn một chút: tới 21% ở tông giữa, và tới 44% ở chỗ gần đen của một ảnh. Vân thật rất mờ ở chỗ tối cũng được giữ yên như hạt, nên tăng tương phản ít hơn trước. Màu da được nhận theo sắc nên đồ vật cùng màu cũng được tăng ít hơn. Ảnh 12 megapixel mất thêm khoảng 5–6 giây; bấm Dừng thì ngắt trong chưa tới 1 giây.

## 13. Làm rõ chữ mờ

**Vấn đề.** Người dùng gửi ảnh chụp màn hình bằng phóng số của điện thoại: chữ sáng bị nhòe, phồng lên và dính nhau. Tự động đọc độ mờ là 0,70 (tức là nét) vì điện thoại đã tăng nét các cạnh, nên chỉ chỉnh Sáng & màu. Phục hồi AI, Khử mờ ở mức tối đa 2,8 px và cách thu nhỏ rồi phóng lại bằng AI đều không tách được chữ.

**Cách làm** (`letters.py`):
1. *Đổi độ sáng về lượng ánh sáng*, vì mờ xảy ra trên ánh sáng, trước khi điện thoại làm sáng ảnh. Chữ sáng dùng số mũ 4 (điện thoại nén mạnh vùng sáng), chữ tối dùng 2,2.
2. *Tách nền*, rồi khử mờ riêng phần sáng hơn và phần tối hơn nền bằng Richardson–Lucy 30 vòng. Mỗi phần không xuống dưới nền được, nên không có viền tối quanh chữ.
3. *Độ mờ tự đo:* lấy mức mờ lớn nhất còn giải thích được ảnh (sai số dưới 9%). Điện thoại tăng nét làm số đo thấp hơn thật, nên khi chữ mờ rõ thì dùng ít nhất 9% chiều cao chữ, nhiều nhất 14%.
4. *Chống rỗng nét:* chỗ nét đều thì giữ nguyên, và nét của chữ còn nét không được đậm hơn nét đậm nhất gần đó.

Chỉ phần đo và tìm nền dùng bản thu nhỏ; ảnh được khử mờ thẳng trên lưới gốc. Làm trên bản thu nhỏ rồi phóng lại cho kết quả ngang nhau và nhanh hơn, nhưng trái với cam kết không lấy mẫu lại ở 1×. Ảnh 3,7 MP mất khoảng 3 giây, 16 MP khoảng 13 giây.

**Đo.** Tesseract đọc 24 trang giả lập (ba phông, có mờ, cháy sáng, nhiễu, tăng nét và JPEG), rồi đếm tỉ lệ ký tự sai, bỏ dấu tiếng Việt:

| Cách | Chữ sáng, mờ 2,5 / 4 / 5,5 / 7 px | Chữ tối, mờ 2,5 / 4 / 5,5 / 7 px | Trung bình | Ảnh của người dùng |
|---|---|---|---|---|
| Không làm gì | 0,08 / 0,11 / 0,13 / 0,57 | 0,06 / 0,09 / 0,19 / 0,62 | 0,232 | 0,465 |
| Phục hồi AI 80% | 0,08 / 0,11 / 0,15 / 0,55 | 0,05 / 0,09 / 0,19 / 0,66 | 0,235 | 0,498 |
| **Làm rõ chữ mờ 55%** | 0,06 / 0,11 / 0,13 / **0,33** | 0,06 / 0,07 / 0,12 / **0,35** | **0,153** | **0,405** |

Ảnh của người dùng được đọc ở hai cỡ rồi lấy trung bình. Mức 80% giúp chữ tối mờ nặng nhưng làm chữ sáng kém đi, nên mặc định là 55%.

**Khi nào Tự động chọn.** Ảnh phải có chữ xếp thành hàng trên nền đều, dài bằng ít nhất 20 từ, chiếm ít nhất 75% diện tích các nét tìm thấy, và độ mờ từ 3,5% chiều cao chữ và từ 0,7 px. Độ dài được tính thay cho số từ, vì mờ nặng làm cả hàng dính thành một nét; trước đó các trang như vậy bị bỏ sót. Mức 0,7 px để chữ rất nhỏ mà nét không bị tính nhầm. Chiều cao đo được phải gần chiều cao hàng chữ, nếu không thì phép đo đã nhầm vật khác. Ảnh chữ thử đạt 92–100%, ảnh thường cao nhất 50%. Trang nét đo được 1,2–2,0%, ảnh của người dùng 4,0%. Trong 34 ảnh thật, chỉ một ảnh được nhận là chữ (ảnh chụp màn chiếu) và nó đủ nét nên được để yên. Các ảnh này cũng được thử ở cạnh dài 1400, 900 và 600 px, không ảnh nào bị chọn nhầm. Trên 70 trang giả lập, mọi trang mờ từ 1,2 px được chọn và không trang nào mờ từ 0,7 px trở xuống bị chọn.

**Ảnh phóng số không có chữ** vẫn dùng Phục hồi AI như trước. Trên năm ảnh giả lập phóng số ×3, Tự động chọn đúng cách này và tăng 0,2–0,6 dB. Thu nhỏ rồi phóng lại bằng AI hơn thêm 0,1–0,6 dB nhưng nhìn không khác rõ, nên không thêm.

**Giới hạn.** Nét đã dính hẳn vẫn dính, và dấu tiếng Việt dễ sai nhất. Tool không đoán chữ. Trang chữ còn nét mà tự chọn cách này thì có thể khó đọc hơn một chút, vì vậy Tự động không chọn. Nền có vân hoặc ô sáng bên cạnh có thể bị lốm đốm. Mới thử với một ảnh thật.

## 14. Mở ảnh HEIC và ảnh lớn

Trước đây trang nhờ máy tính đổi HEIC sang PNG rồi gửi lại chính PNG đó mỗi lần xử lý. Giờ trang giữ tệp gốc và gửi tệp gốc; bản JPG chỉ để hiện lên màn hình khi trình duyệt không mở được HEIC.

| Ảnh HEIC iPhone 12 MP, 2,2 MB | Trước | Nay |
|---|---|---|
| Tải về khi mở | 13,8 MB | 4,7 MB, hoặc 0 nếu trình duyệt xem được HEIC |
| Gửi lên mỗi lần xử lý | 13,8 MB | 2,2 MB |

Ô chọn ảnh có thêm `image/*`: theo mã nguồn WebKit, thiếu nó thì iPhone đưa bản JPG đã nén lại thay cho tệp gốc. Chưa kiểm chứng trên iPhone thật.

## 15. Bản đồ chỗ đã đổi

Trình duyệt tự so ảnh gốc với kết quả, nên không gửi thêm gì và không đụng tới tệp lưu. Một điểm ảnh được tính là "đổi đủ thấy" khi có kênh màu lệch từ 6/255 trở lên, cùng mức với `visible_change` trong `app.py`. Màu sáng dần tới mức lệch 40/255.

**Kiểm tra với số đo của máy tính** ở 1×: 47% và 47%, 28% và 28%, ảnh HEIC 12 MP 57% và 56%, ảnh 24 MP được thu nhỏ 74% và 73%. Lưu dạng JPG thì bản đồ còn tính cả phần nén: một vùng cắt nhiều chi tiết tăng từ 25% lên 34%.

**Khi phóng to** có hai cách so. So ở cỡ ảnh gốc thì AI ×2 và ×4 chỉ hiện 1%, bằng bicubic, vì mạng phóng được sửa cho khớp với ảnh gốc ở cỡ đó. Vì vậy bản đồ so ở cỡ kết quả, với ảnh gốc được trình duyệt phóng thường: trên ảnh mẫu, bicubic 4–5%, AI ×2 10%, AI ×4 ở mức 100% là 13%. Trình duyệt nội suy khác bicubic của tool, nên phép phóng thường cũng không về 0; trên hai ảnh thật là 1–10%.

Ảnh 12 MP mất khoảng 0,1 giây và ảnh phóng ×2 khoảng 0,35 giây trên máy tính. Chưa đo trên điện thoại.

## 16. Hạt phim

Hạt được thêm sau mọi bước khác, kể cả sau khi phóng, nên không bước nào khử nó đi. Hạt giống nhau ở ba kênh màu, mạnh nhất ở vùng sáng vừa (độ lệch chuẩn 24 mức xám ở 100%) và bằng 0 ở đen, trắng hẳn. Bán kính hạt là cạnh dài chia 3600, ít nhất 0,45 px, để ảnh lớn và ảnh nhỏ trông giống nhau khi xem vừa màn hình.

- Xem ba ảnh thật ở 20, 40 và 70%: 20% chỉ thấy khi xem 100%, 40% thấy rõ mà mặt người vẫn ổn, 70% đã sạn trên da.
- Ảnh 16 MP mất khoảng 0,6 giây. Một ảnh 5 MP lưu JPG tăng từ 1,8 lên 2,6 MiB ở mức 40%.
- Cùng một ảnh luôn ra cùng một hạt. Tự động không bao giờ tự bật, và `X-Changed` đo trước khi thêm hạt.

## 17. Mô hình AI chuyên làm rõ chữ: đã thử, không đưa vào

Khảo sát và đo ngày 2026-12-25. Trong các mô hình tìm được, chỉ [Restormer cho chữ mờ](https://huggingface.co/VaishV/RestormerForTextDeblurring) được tải và chạy thử.

| Mô hình | Giấy phép | Dung lượng | Nhận xét |
|---|---|---|---|
| [Restormer cho chữ mờ](https://huggingface.co/VaishV/RestormerForTextDeblurring) | MIT | 105 MB | Học riêng trên chữ bị mờ. **Đã đo, xem dưới.** |
| [DocRes](https://github.com/ZZZHANG-jx/DocRes) | MIT | 183 MB | Mô hình phục hồi tài liệu, có chế độ khử mờ nhưng đó không phải điểm mạnh. Chưa thử. |
| [NAFNet của OpenCV](https://huggingface.co/opencv/deblurring_nafnet) | MIT | 92 MB | Học trên ảnh rung chung, không phải chữ. Chưa thử. |
| [1x Focus](https://openmodeldb.info/models/1x-Focus) | CC BY-NC-SA | chưa tra | Khử mờ chung, không cho dùng thương mại. Chưa thử. |
| [TiGeSR](https://huggingface.co/mxluocv/TiGeSR) | Apache 2.0 | trên 3 GB | Mô hình khuếch tán, quá nặng cho máy này. Chưa thử. |

**Cách thử.** Trọng số được đổi sang OpenVINO và cho kết quả khớp với PyTorch (lệch lớn nhất 0,0003). Mô hình có tác dụng rõ nhất với chữ tối, nền sáng, cỡ nhỏ, nên được đo ở điều kiện thuận lợi nhất tìm được: đổi ảnh thành chữ tối trên nền trắng đều, thu còn 33% rồi phóng lại. Thu còn 25%, 42% hoặc chỉ đảo màu đều không hơn.

Tỉ lệ ký tự Tesseract đọc sai, bỏ dấu tiếng Việt, cùng bộ đo với mục 13:

| Cách | 24 trang giả lập | Riêng trang mờ 7 px (chữ sáng / tối) | Ảnh thật, trung bình 7 cỡ đọc | Chữ số sai (8 trang) |
|---|---|---|---|---|
| Không làm gì | 0,232 | 0,571 / 0,618 | 0,454 | 0,28 |
| **Làm rõ chữ mờ 55%** (đang dùng) | 0,153 | 0,328 / 0,353 | **0,393** | **0,18** |
| Restormer | **0,138** | 0,269 / 0,273 | 0,488 | 0,24 |
| Làm rõ chữ mờ rồi Restormer | chỉ đo 8 trang: ngang nhau | – | 0,395 | 0,23 |

**Vì sao không đưa vào.**
- Trên ảnh thật, Restormer làm chữ khó đọc hơn cả khi để nguyên. Có thể vì điện thoại đã tăng nét và làm cháy sáng ảnh, khác với kiểu mờ mà nó học.
- Nó có thể vẽ thành ký tự khác mà trông vẫn sắc nét: khi chạy thẳng trên một trang giả lập, "14:35" thành "14:36" và "the" thành "tho". Cách đang dùng không đoán chữ; nét dính thì vẫn dính.
- Mỗi ô 256 × 256 mất 1,25 giây trên GPU của máy. Tám trang và ảnh thật mất 77 giây, còn cách đang dùng mất 12 giây.

Giới hạn của phép đo: chỉ có một ảnh thật, và chữ số chỉ đếm trên 8 trang. Nếu thử lại, nên có thêm vài ảnh chữ mờ thật chụp bằng điện thoại.

## 18. Trang chữ nhỏ bị nhầm là nhiều hạt

Đo ngày 2026-12-25 trên 8 trang chữ dựng bằng máy (sáu trang nền trắng, hai trang nền tối, cỡ chữ 10–16 px).

**Lỗi.** Cách ước lượng hạt cũ tìm chỗ phẳng trong ảnh. Trang chữ dày gần như không có chỗ phẳng, nên nó đo trúng nét chữ: cả sáu trang nền trắng, dù sạch hoàn toàn, đều bị cho là có hạt 15–33 mức xám và bị khử ở mức 0,44–0,70. Trang nền tối thì ngược lại, có hạt thật cũng chỉ được chỉnh nhẹ.

**Cách đo mới** (`recommendations.page_noise`, chỉ dùng khi ảnh giống trang chữ và giữa các dòng có hàng trống). Đèn rải rác và tường gạch có thể giống trang chữ nhưng không có hàng trống nào, nên không đi đường này. Lấy trung vị 31 × 31 làm màu giấy, bỏ các nét chữ và viền của chúng, rồi đo độ lệch của phần giấy còn lại. Phép đo dùng hiệu chéo giữa bốn điểm ảnh cạnh nhau, vì nếu chỉ so với màu giấy thì chữ hơi mềm nét cũng bị coi là bẩn (10–18 thay vì 0,2–1,2). Giấy trắng cắt mất nửa số hạt nên được bù lại.

| Trang | Sạch | JPEG Q95 | Q85 | Q70 | Q40 | Hạt σ 5 | Hạt σ 10 | Hơi mềm nét |
|---|---|---|---|---|---|---|---|---|
| Độ bẩn đo được | 0 | 1,8–2,0 | 5,0–5,5 | 7,3–8,8 | 7,4–9,3 | 3,4–3,6 | 5,7–6,7 | 0,2–1,2 |

Dưới 2,5 thì chỉ chỉnh nhẹ như trang sạch. Từ đó trở lên thì khử bằng FFDNet ở mức (độ bẩn)² ÷ 100, trong khoảng 0,20–0,70.

**Tự động trước và sau khi sửa,** PSNR (dB) / SSIM trung bình trên 5 trang:

| Trang | Trước | Sau |
|---|---|---|
| Sạch | 37,36 / 0,9967 | **45,44 / 0,9988** |
| JPEG Q95 | 36,76 / 0,9949 | **41,61 / 0,9962** |
| JPEG Q85 | 34,03 / 0,9841 | **36,80 / 0,9953** |
| JPEG Q70 | 30,18 / 0,9649 | **31,84 / 0,9901** |
| JPEG Q40 | 25,59 / 0,9334 | **26,49 / 0,9661** |
| JPEG Q20 | 22,04 / 0,8864 | **22,18 / 0,8971** |
| Hạt σ 5 | 34,63 / 0,9780 | **39,81 / 0,9978** |
| Hạt σ 10 | 32,62 / 0,9639 | **35,12 / 0,9958** |

**Trước khi phóng ×2** cũng dùng cùng mức đó. Trước đây trang nén được phóng luôn. Đo với AI 55% trên 4 trang, SSIM khi phóng luôn → khi khử ở mức gần nhất: Q85 0,927 → 0,957 (mức 0,20), Q70 0,883 → 0,954 (0,50), Q40 0,832 → 0,927 (0,50), hạt σ 10 0,933 → 0,961 (0,35). Trang chữ sạch nhưng rung theo đường thẳng thì vẫn được Khử mờ trước khi phóng, như ở 1×.

**Giới hạn.** Chỉ đo trên trang dựng bằng máy; chưa có ảnh chụp trang giấy thật. Trong 34 ảnh thật không ảnh nào giống trang chữ, nên kết quả của chúng không đổi. Trang nén rất nặng (Q20) vẫn được khử nhẹ hơn mức tốt nhất.

**Trang chụp nghiêng** (`recommendations._turned_print`). Trang chữ nhỏ nghiêng từ 3° làm các hàng trống biến mất. Ảnh trượt phép thử thẳng nay được xét thêm một lần:

1. Nắn thử 15 góc từ −7° đến 7°, lấy góc có nhiều hàng trống nhất. Trang chữ nghiêng thường có từ 0,16 trở lên; đèn rải rác có tới 0,11 do ngẫu nhiên, hàng rào có thanh ngang 0,09. Ngưỡng là 0,14.
2. Xem các cột có lặp lại ở đoạn 64 px bên dưới không. Cửa sổ sáng đèn và song sắt lặp đúng cột (tương quan 0,57–1,0), chữ thì không (nhiều nhất 0,53, ở phông đơn cách). Ngưỡng là 0,56. Mỗi chỗ được chọn góc riêng trong khoảng ±16°, vì tòa nhà chụp chếch có các cột chụm lại.

Bảng số liệu cũng lặp cột (0,7–0,95), nên bước 2 chỉ dùng cho ảnh trượt phép thử thẳng. Nhờ vậy mọi ảnh trước đây được nhận là trang chữ vẫn được nhận như cũ.

Quét hơn 1.100 ảnh (trang chữ và bảng ở nhiều góc, có hạt, nén, nhòe, cong, chụp chếch; gạch, hàng rào, đèn, tòa nhà; ảnh thật): nhận thêm 45 ảnh, tất cả đều là trang chữ hoặc bảng. Tự động trên ba trang nghiêng 4° và −6°, PSNR trước → sau: sạch 40,3 → 48,0 dB, hạt σ 5 37,4 → 40,7, hạt σ 10 34,5 → 35,8, JPEG Q70 31,7 → 31,9 (có trang kém đi 1,3 dB).

Còn lại: chữ 12 px giãn dòng sát (1,15) nghiêng 6° chỉ có 0,12 hàng trống nên vẫn bị bỏ sót, bảng chữ nhỏ có đường kẻ nghiêng từ 3° cũng vậy. Bước này thêm khoảng 10 ms. Phép thử thẳng từ trước đã nhận nhầm tòa nhà có cửa sổ sáng đèn đều hàng, song ngắn và lưới đèn LED khi chụp gần thẳng; phần này chưa sửa.

## 19. Phục hồi khuôn mặt bằng CodeFormer

Đo và tích hợp ngày 2026-12-25. Mục tiêu là làm rõ khuôn mặt nhỏ hoặc hơi mờ trong ảnh chụp người ở 1×, không đổi điểm ảnh ngoài vùng khuôn mặt, và không để Tự động tự bật.

**Mô hình và kiểm tra chuyển đổi.** Dùng bản chính thức [CodeFormer v0.1.0](https://github.com/sczhou/CodeFormer) (S-Lab License 1.0, chỉ phi thương mại, đặt ở `models_local/codeformer.onnx`, ngoài git) kèm bộ dò 5 điểm mốc [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT, trong `models/`). Đồ thị ONNX (opset 18, `adain=True`, nạp trọng số bằng `weights_only=True`) cho sai khác `0,00` so với PyTorch gốc.

So sánh OpenVINO trên Intel Core Ultra 7 155H (Intel Arc iGPU, 16 GB RAM) trên mặt phi hành gia NASA và một mặt ảnh điện thoại cắt sẵn ở `w = 0,5 / 0,7 / 0,85`:

| Thiết bị / độ chính xác | Biên dịch | Suy luận ấm (1 mặt) | Lệch tối đa so với CPU f32 | % điểm lệch > 1 mức xám |
|---|---:|---:|---:|---:|
| CPU `f32` | 2,21 s | 1,74 s | 0 (so với PyTorch ≤ 1 mức xám) | 0,00% |
| **GPU `f32`** | ~19–25 s (lần đầu) | **0,47 s** (~3,7× nhanh hơn CPU) | **1 mức xám** | **0,00%** |
| GPU `f16` (loại) | ~17 s (lần đầu) | 0,23 s | **51–104 mức xám** | **5,1–11,8%** |

**Vì sao GPU bắt buộc dùng `f32`.** Dù sai số RMSE tương đối của GPU `f16` chỉ 1,3–2,9%, sai số làm tròn 16 bit làm phép `argmax` chọn nhầm mã trong bảng mã rời rạc (VQ codebook) của Transformer, tạo các đốm lệch cục bộ tới 51–104/255 (ví dụ quanh đồng tử mắt). `face.py` ép GPU chạy `f32` và đối chiếu với kết quả CPU đã lưu sẵn (`models/codeformer_check.png`, lệch tối đa 3 mức xám) mà không biên dịch thêm bản CPU song song để tiết kiệm RAM; nếu GPU sai hoặc lỗi thì mới chuyển sang CPU `f32`.

**Dò khuôn mặt nhiều cỡ không dùng `cv.resize`.** YuNet chỉ dò tốt khuôn mặt khoảng 10–300 px. Để không vi phạm quy tắc cấm `cv.resize` ở 1×, `detect_faces()` giảm nửa bản sao bằng `cv.pyrDown` cho tới khi cạnh dài ≤ 2400 px, dò ở cỡ đó và thêm một lần `cv.pyrDown`, rồi gộp trùng theo IoU 0,38. Lọc giữ mặt có điểm ≥ 0,80, cạnh ngắn hộp mặt ≥ 40 px và hệ số phóng từ ảnh vào khung 512 × 512 (tính từ ma trận căn mặt) ≥ 0,8. Thử trên 34 ảnh thật: 13 ảnh có 1–4 khuôn mặt phù hợp được nhận đủ không sót mặt mục tiêu nào, 21 ảnh còn lại (gồm phong cảnh, đèn đêm, động vật, mặt cận cảnh lớn đã nét và ảnh không có người) đều cho 0 mặt; ảnh trang chữ, tường gạch, đèn LED đêm và nhiễu thuần cũng cho 0 mặt.

**Số đo tham khảo trên ảnh phi hành gia NASA** (chỉ có 1 khuôn mặt, đo riêng vùng hộp mặt để tham khảo, không dùng thay đánh giá mắt trên ảnh thật):

| Ca giả lập (vùng mặt) | Ảnh đầu vào | Phục hồi AI 1× | CodeFormer `w = 0,5` | `w = 0,7` | **`w = 0,85`** |
|---|---:|---:|---:|---:|---:|
| Ảnh gốc đã nét | ∞ / 1,000 | **42,27 / 0,995** | 33,07 / 0,955 | 34,94 / 0,970 | 36,37 / 0,977 |
| Mờ σ 2 + JPEG Q75 | 25,04 / 0,747 | 25,77 / 0,767 | 26,48 / 0,815 | 26,65 / 0,823 | **26,75 / 0,827** |
| Zoom số ×3 (nhỏ) | 27,40 / 0,833 | **28,39** / 0,853 | 27,74 / 0,852 | 27,95 / 0,859 | 28,02 / **0,861** |
| Nhiễu mạnh σ 18 | 26,71 / 0,728 | **30,54 / 0,861** | 28,04 / 0,833 | 28,48 / 0,845 | 28,74 / 0,850 |
| Nén JPEG nặng Q15 | 29,11 / 0,852 | **29,85 / 0,874** | 28,79 / 0,857 | 29,19 / 0,867 | 29,41 / 0,871 |
| Hỗn hợp (mờ + nhiễu + Q50) | 27,34 / 0,804 | **28,22** / 0,831 | 27,61 / 0,830 | 27,90 / 0,838 | 28,06 / **0,843** |

Trên ảnh thật, `w = 0,5` và `0,7` vẽ lại nét mạnh hơn nhưng dễ lệch nét người thật; `w = 0,85` giữ nét tự nhiên hơn và được chọn làm mức mặc định ở độ mạnh 55% (`tỉ lệ trộn = min(1, strength / 0,55)`).

**Thời gian và RAM trên server thật** (`app.py`, Intel Arc iGPU, 16 GB RAM):
- Lần chạy đầu tiên (kiểm tra SHA-256 theo khối, biên dịch GPU `f32`, đối chiếu ảnh mẫu NASA và xử lý 4 khuôn mặt): **25,8–29,5 giây**. Lần đầu biên dịch chạy ở luồng phụ, luồng chính gọi `runtime.step()` mỗi 50 ms để nút **Dừng** ăn ngay.
- Các lần sau khi mô hình đang nạp: **0,53–0,59 giây** (ảnh nhỏ, 1 mặt), **1,06 giây** (ảnh 2 MP, 1 mặt), **1,30–2,35 giây** (ảnh 4–5 MP, 2–4 mặt); ảnh không có mặt mất **0,37 giây** và không nạp mô hình.
- RAM của tiến trình `app.py`: trước khi nạp **62,0 MB** RSS (785,3 MB commit) → đỉnh lúc biên dịch **1.963,3 MB** RSS (3.125,8 MB commit) → giữ khi đang nạp **1.502,3 MB** RSS (2.344,2 MB commit) → sau 60 giây không dùng tự giải phóng còn **176,5 MB** RSS (1.082,3 MB commit), giải phóng khoảng 1,33 GB RSS và 1,26 GB commit; lần gọi sau tự nạp lại bình thường.

**Điểm yếu và giới hạn cần lưu ý:**
- **Chi tiết là do AI đoán:** mô hình có thể **đổi màu mắt**, làm mờ hoặc vẽ sai **tàn nhang, nốt ruồi** và cấu trúc răng/lông mi nhỏ. Không dùng để nhận dạng danh tính.
- **Mất nét ở mặt lớn:** mọi mặt đều qua khung cố định 512 × 512; khuôn mặt cận cảnh vốn lớn hơn khung này sẽ bị thu nhỏ rồi phóng ngược làm bệt kết cấu da, nên chế độ bỏ qua các mặt có hệ số vào khung 512 dưới 0,8.
- **Kém các chế độ hiện có khi ảnh nhiều nhiễu hạt hoặc nén JPEG mạnh:** trên ca nhiễu σ 18 và JPEG Q15, cả PSNR lẫn SSIM vùng mặt đều thấp hơn **Phục hồi AI 1×**, đồng thời vùng nền ngoài khuôn mặt không được khử nhiễu/khối. Những ảnh đó nên dùng **Khử nhiễu AI**, **Giảm nén AI** hoặc **Phục hồi AI** trước.
- **Ảnh vốn đã nét:** chạy lên mặt đã nét làm giảm độ khớp điểm ảnh (42,27 → 36,37 dB ở ảnh phi hành gia).
- **Ảnh đen trắng:** mô hình tự sinh màu nhẹ trên ảnh xám nếu không chặn, nên `face.py` giữ ba kênh bằng nhau khi ảnh vào là ảnh xám.
- **Mặc định tắt:** nằm trong **Công cụ nâng cao**, không đưa vào bảng đo PSNR, không dùng làm bước trước khi phóng, và **Tự động** không bao giờ tự chọn. Ghép bằng mặt nạ hình elip viền mềm đảm bảo mọi điểm ảnh ngoài vùng mặt giữ nguyên từng giá trị.

## 20. Đếm ảnh rung trước khi thêm mô hình khử rung

Đo ngày 2026-12-26. Câu hỏi là có đáng thử [NAFNet](https://github.com/megvii-research/NAFNet) để khử rung không, nên việc đầu tiên là đếm xem ảnh thật có bao nhiêu tấm bị rung. Chưa tải và chưa đo mô hình nào.

**Cách đo.** Rung tay làm nhòe cả ảnh, nên ảnh còn cạnh sắc ở mọi hướng thì không bị rung. Bản sao của ảnh được thu về cạnh dài tối đa 1600 px rồi xét hai dấu hiệu:

1. *Cạnh mềm.* Chia ô 160 px, đo độ rộng cạnh theo 6 hướng bằng `_edge_sigma` (mục 6), lấy mức 10% nét nhất của mỗi hướng. `M` là giá trị của hướng mềm nhất.
2. *Vạch trong phổ.* Độ lệch chuẩn của log phổ trung bình sau khi trừ trung bình từng vòng tần số (mục 7). Vệt rung thẳng hay cong thường làm số này tăng.

Nghi rung rõ: `M` từ 0,80 (hoặc quá ít cạnh để đo) và vạch từ 0,30. Chưa chắc: `M` từ 0,60 và vạch từ 0,36, hoặc `M` từ 0,80 mà không có vạch. Còn lại coi là không rung, trừ một ảnh hòa nhạc quá nhiều hạt để đo cạnh, được xếp vào chưa chắc.

**Thử lại bằng rung giả lập** trên các ảnh của chính bộ này, thêm nhiễu và JPEG Q85. 16 ảnh qua Zalo gồm cả 2 ảnh chưa chắc, vốn đã gần ngưỡng. Mỗi ô ghi số ca được xếp vào nghi rung rõ hoặc chưa chắc:

| Vệt rung | 16 ảnh qua Zalo | 10 ảnh tải từ mạng |
|---|---:|---:|
| Thẳng 4 px | 32/32 | 18/20 |
| Thẳng 8 px | 32/32 | 18/20 |
| Thẳng 16 px | 32/32 | 20/20 |
| Cong 4 px | 43/48 | 23/30 |
| Cong 8 px | 46/48 | 28/30 |
| Cong 16 px | 48/48 | 25/30 |

**Kết quả** trên 34 ảnh thật:

| Nhóm ảnh | Không rung | Nghi rung rõ | Chưa chắc |
|---|---:|---:|---:|
| 17 ảnh qua Zalo | 14 | 1 | 2 |
| 4 ảnh chân dung nhỏ (365–664 px) | 1 | 3 | 0 |
| 13 ảnh gốc điện thoại tải từ mạng | 10 | 1 | 2 |

Ở 14 ảnh Zalo không rung, `M` từ 0,36 đến 0,71; ảnh nghi rung rõ là 0,96.

**Quyết định: chưa thêm NAFNet.** Ảnh rung quá ít so với cái giá của một mô hình nữa: thêm một tệp lớn, thêm RAM và một đợt kiểm tra riêng cho ảnh chân dung đêm. Khử mờ với **Rung có hướng** (mục 7) vẫn là cách tool dùng cho ảnh rung.

**Giới hạn:**
- Các ngưỡng được chọn khi đã nhìn số đo của chính 34 ảnh này, nên tỉ lệ bắt được ở trên có thể cao hơn thực tế.
- Kết quả chỉ dựa trên số đo, chưa được xác nhận bằng mắt.
- Không đo được ảnh chỉ nhòe một phần, ví dụ người đang đi trên nền nét. Một phép đo theo ô đã được thử, nhưng nó bỏ sót nhiều ca giả lập nên không dùng.
- Bộ ảnh không được chọn để tìm ảnh rung. Người chụp thường xóa ảnh rung, nên tỉ lệ thật trong điện thoại có thể cao hơn.

**Khi nào xem lại:** khi có thêm ảnh rung thật cần cứu. Lúc đó đo NAFNet ngoài dự án trên chính các ảnh ấy, so với cách khử mờ đang có, trước khi tích hợp.

## 21. Lệnh đo chung và các chỉ số đã xét

Đo ngày 2026-12-27. `scripts/evaluate_all.py` gom các phép đo có sẵn vào một lệnh và thêm FPS, RAM, bộ nhớ GPU. Trước đó phóng ảnh và video chỉ đo được từng tệp trên trang web, còn script tạo các bảng ở mục 5 và 8 không được lưu lại.

**Bộ mẫu** đều có sẵn hoặc dựng bằng code: hai vùng cắt của ảnh NASA (cho phục hồi 1×) và cả ảnh NASA 512×512 (cho phóng ảnh), hình chữ, một cảnh đêm có đèn nhỏ, và clip mẫu của tab Video. Cảnh đêm được thêm vì điểm trung bình từng tăng trong khi đèn LED biến mất. Nó là mẫu có lợi ít nhất theo PSNR ở cả 12 dòng phóng ảnh (theo SSIM thì có 5/12 dòng mẫu kém nhất là ảnh NASA).

**Độ lặp lại.** Chạy hai lần, cả 408 số đo chất lượng giống nhau đến chữ số cuối. Thời gian thì không: cùng một việc chênh tới 37% giữa các lần, và tới 1,8 lần khi máy đang chạy việc nặng khác. Lệnh chỉ báo chậm đi khi quá 1,5 lần và quá 10 ms, kèm lời nhắc đo lại. Bộ nhớ GPU và RAM phần ảnh ổn định (lệch không quá 5%), nhưng RAM video lệch tới khoảng 20% giữa các lần chạy nên ngưỡng báo tốn RAM hơn đặt ở 1,35 lần. Ngưỡng báo kém đi của chất lượng là 0,1 dB, 0,003 SSIM và 0,05 mức nhấp nháy.

**Tốc độ và bộ nhớ** trên Core Ultra 7 155H, Intel Arc, video ×2 AI ghép khung:

| Khung vào | ms mỗi khung | FPS | RAM cao nhất | Bộ nhớ GPU |
|---|---:|---:|---:|---:|
| 320×180 | 76 | 13,2 | 305 MB | 32 MB |
| 640×360 | 264 | 3,8 | 552 MB | 112 MB |
| 1280×720 | 1244 | 0,80 | 1318 MB | 427 MB |
| 1920×1080 | 3093 | 0,32 | 2591 MB | 947 MB |

Ảnh 1920×1080 (đo lại ngày 2026-12-28 bằng đúng mức khử hạt tự động như khi đo chất lượng và trên trang web, chạy trên GPU): Phục hồi AI 4,0 giây và 435 MB RAM (108 MB GPU), phóng AI ×2 5,4 giây và 469 MB RAM (108 MB GPU). Bảng video phía trên là lần nhanh nhất trong ba lần đo ngày 2026-12-27, riêng video 1080p chỉ đo được một lần vì hai lần kia thiếu RAM trống. Máy lúc đó mở nhiều ứng dụng, nên số có thể chậm hơn bình thường: README ghi khoảng 2 giây mỗi khung 1080p. RAM của ảnh gần như không tăng theo cỡ vì mạng chạy theo ô; cột RAM cao nhất gồm cả lúc chuẩn bị mô hình OpenVINO. GPU này là loại tích hợp, dùng chung RAM, nên không có VRAM riêng để đo. Mỗi cỡ video chỉ đo 6–12 khung nên số FPS nhỉnh hơn video dài: đo riêng ở 640×360 với AI ghép khung, FPS đo bằng 6 khung cao hơn 40 khung khoảng 19% (vì hai khung đầu và cuối ghép ít khung lân cận hơn).

**Chỉ số đã xét nhưng chưa đưa vào:**

- *NIQE* (không cần ảnh gốc). Bản dựng theo bài báo, thống kê lấy từ 25 ảnh trên máy chứ không phải tệp chính thức, thử trên 8 ảnh khác phóng ×4. Nó chấm AI 100% tốt hơn cả ảnh gốc sạch ở 5/8 ảnh (sạch) và 6/8 ảnh (giống ảnh điện thoại), trong khi PSNR và SSIM trung bình đều chọn AI 50%. Dùng nó để chọn cách xử lý thì sẽ thiên về vẽ thêm chi tiết.
- *BRISQUE.* OpenCV có sẵn hàm nhưng gói cài không kèm tệp mô hình. Chưa thử.
- *Sai số bù chuyển động không cần bản gốc.* Nó chấm bicubic bị làm mờ là ổn định hơn AI ghép khung ở 3/4 clip giả lập và 4/4 clip thật. Phép đo nhấp nháy của mục 8 không bị lừa ở cả 4 clip giả lập, nên được giữ.
- *LPIPS.* Chưa thử vì phải tải trọng số AlexNet 233 MB.

**Giới hạn.** Mọi điểm chất lượng vẫn đo trên lỗi giả lập, và phần video chỉ có một clip dựng từ ảnh tĩnh nếu không thêm `--video`. Điểm tốt lên chưa đủ để đổi cách xử lý; vẫn phải xem ảnh thật.
