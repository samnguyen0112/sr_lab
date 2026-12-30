# Luật làm việc với SR Lab v4

Tool cá nhân phục hồi ảnh và phóng ảnh, video. Python 3.12, Flask và OpenVINO, chạy trên Windows với GPU Intel Arc và 16 GB RAM, không có CUDA. Chủ dự án mở trang bằng trình duyệt trên máy tính hoặc trên iPhone qua Tailscale. Trả lời chủ dự án bằng tiếng Việt.

Cách dùng: `README.md`. Số đo và lý do của từng quyết định: `docs/NGHIEN-CUU.md`; tệp này dài, chỉ đọc mục liên quan. Danh sách thử trên điện thoại: `docs/KIEM-THU.md`.

## Cấu trúc thư mục

```text
app.py, START-WINDOWS.bat   mở tool
srlab/                      toàn bộ mã Python
  core/     engine (chạy mô hình), runtime (tiến độ, nút Dừng), paths (đường dẫn)
  image/    phục hồi 1×, phóng ảnh, Tự động (recommendations), vùng chọn, cắt vùng
  video/    đọc ghi video, phóng video, khử nhấp nháy
  bench/    phép đo PSNR, SSIM, nhấp nháy
  server/   máy chủ Flask: app, video_api, batch (danh sách ảnh), replies
web/                        trang web
scripts/                    lệnh đo: evaluate_all.py, evaluate_v4.py
models/                     mô hình đi kèm, nguồn và giấy phép
models_local/               mô hình tự cài, không nằm trong git
docs/                       NGHIEN-CUU.md, KIEM-THU.md
tests/, examples/           test và ảnh mẫu
evaluation/, real-comparisons/   kết quả đo và ảnh riêng, không nằm trong git
```

- Tệp Python mới đặt vào đúng nhóm trong `srlab/`. Nhóm sau được import nhóm trước, không ngược lại: `core` → `image` → `video` → `bench` → `server` (`tests/test_layout.py` canh việc này).
- Import đủ tên, ví dụ `from srlab.image.restore import restore_image`. Đường dẫn tới thư mục của dự án lấy từ `srlab/core/paths.py`, không tự đếm thư mục cha.
- Dưới đây, tên tệp không kèm thư mục (ví dụ `tone.py`) là tệp trong `srlab/`.

## Cách làm việc

1. **Mỗi lần một việc, trên một nhánh riêng.** Trước khi bắt đầu, chạy `git status`. Có thay đổi không phải của bạn thì dừng và hỏi, vì có thể một công cụ khác đang sửa cùng thư mục.
2. **Không tự commit, merge hay push.** Xong việc thì đưa lệnh để chủ dự án tự chạy. Lời nhắn commit là một dòng tiếng Việt không dấu, ví dụ `Them hat phim`.
3. **Hỏi trước khi:** tải mô hình, thêm gói vào `requirements*.txt`, đổi lựa chọn của Tự động, đổi giá trị mặc định, xóa tệp không phải do bạn tạo.
4. **Chỉ làm phần được giao.** Thấy lỗi hoặc ý hay ở chỗ khác thì ghi vào báo cáo, không sửa kèm.
5. **Viết test trước**, chạy để thấy nó hỏng đúng lý do, rồi mới viết code. Không sửa hay bỏ một test cũ chỉ để nó đạt.
6. **Báo đúng những gì đã xảy ra:** dán kết quả test, nói rõ phần nào chưa thử và ca nào kém đi. Trình duyệt giả lập không phải iPhone thật.

## Không được phá

- **Giữ 1× là giữ nguyên lưới điểm ảnh.** Không thu nhỏ hay phóng cả ảnh rồi trả về cỡ cũ. Mô hình chỉ nhận cỡ cố định (ví dụ khuôn mặt 512 × 512) được đổi cỡ bản sao của riêng vùng đó; điểm ảnh ngoài vùng phải giữ nguyên từng giá trị, và phải có test cho việc này.
- **Độ mạnh 0% trả lại đúng ảnh gốc.** Chỉnh theo vùng không đổi điểm ảnh nào ngoài vùng chọn.
- **Mọi thứ chạy trên máy.** Máy chủ chỉ nghe ở `127.0.0.1`. Không gọi dịch vụ ngoài, không dùng CDN hay phông chữ từ xa, không bật lại phần thống kê của OpenVINO (`engine.py` đang tắt).
- **Nút Dừng phải ăn ngay.** Vòng lặp lâu phải đi qua `runtime.tiles()` hoặc gọi `runtime.step()`.
- **Mức của Sáng & màu** (`tone.py`) do chủ dự án chọn bằng mắt và đã chốt. Không chỉnh.
- **Tool của chủ dự án dùng cổng 7860.** Không tắt nó. Chạy thử ở cổng khác và lưu ra thư mục tạm, xem mục Lệnh.

## Ảnh riêng và kho mã

- Coi kho GitHub là công khai. Không đưa vào mã, test hay tài liệu: ảnh của chủ dự án, email, địa chỉ Tailscale, tên máy, đường dẫn cá nhân.
- `real-comparisons/` chứa ảnh riêng và không nằm trong git. Script chạy trên máy được đọc ảnh ở đó để đo. Muốn mở ảnh cho mô hình của bạn xem, tức là gửi ảnh ra khỏi máy, thì phải hỏi trước.
- Test chỉ dùng ảnh trong `examples/` hoặc ảnh tự dựng bằng code.

## Đo trước, đưa vào sau

Cách mới chỉ được đưa vào khi hơn rõ cách đang dùng. Làm theo thứ tự:

1. Viết script đo trong thư mục tạm, chưa sửa tool.
2. So ba cột: không làm gì, cách đang dùng, cách mới. Ảnh giả lập thì đo PSNR/SSIM; ảnh thật không có bản chuẩn thì chỉ so bằng mắt, không gán PSNR.
3. Đo trên ảnh không dùng để chọn tham số. Báo cả trung bình lẫn ca tệ nhất, thời gian chạy và RAM.
4. Luôn thử thêm: ảnh vốn đã nét, ảnh đêm có đèn, ảnh nhiều hạt, ảnh nén mạnh, trang chữ. Điểm trung bình từng tăng trong khi đèn LED biến mất hoặc khuôn mặt bị rạn.
5. Đưa ảnh trước/sau cho chủ dự án xem rồi mới tích hợp.
6. Ghi kết quả vào `docs/NGHIEN-CUU.md`, kể cả khi quyết định không đưa vào.

Đã thử và chưa đưa vào. Không làm lại nếu không có mô hình hoặc dữ liệu mới:

| Cách | Kết quả | Chi tiết |
|---|---|---|
| Thu nhỏ rồi phóng lại bằng AI cho ảnh zoom số | Hơn 0,1–0,6 dB trên 5 ảnh giả lập, nhìn không khác rõ | `docs/NGHIEN-CUU.md` mục 13 |
| Restormer cho chữ mờ | Hơn trên trang giả lập, kém trên ảnh thật, có lúc vẽ sai chữ | mục 17 |
| RealBasicVSR cho video | Số đo không hơn cách ghép khung | mục 8 |
| DeblurGAN-v2 MobileNet | Giảm PSNR ở một số mức rung giả lập | `models/README.md` |
| Tính 16 bit cho Phóng AI, Khử nhiễu AI, Giảm nén AI | Phóng AI/Chữ lệch tới 8–10 mức xám; FFDNet và DnCNN-3 giảm tới 0,13 và 0,15 dB | mục 8 |

## Thêm mô hình AI

- **Nguồn và giấy phép:** chỉ lấy trọng số từ kho chính thức của tác giả. Ghi đường dẫn, giấy phép, kích thước và SHA-256 vào README trong thư mục mô hình, kèm bản sao giấy phép.
- **Đổi định dạng:** làm trong môi trường ảo riêng, ngoài dự án. Không thêm PyTorch vào tool. Kiểm tra kết quả khớp với bản gốc trước khi đo chất lượng.
- **Nạp mô hình:** kiểm tra SHA-256 rồi chạy qua `engine.Network`, như `jpeg_ai.py`.
- **Tệp lớn:** GitHub chặn tệp trên 100 MiB. Mô hình trên 50 MB, hoặc có giấy phép cấm dùng thương mại, thì để trong `models_local/` và thêm thư mục đó vào `.gitignore` ở cùng thay đổi. Khi thiếu tệp, tool vẫn chạy bình thường, chế độ đó báo rõ cách cài, và test phải bỏ qua chứ không hỏng.
- **Bẫy ở `Network._agrees`:** nó so GPU với CPU trên một ô 132 px và chỉ bỏ viền 34 px. Mạng nhìn rộng hơn 34 px, có phép gộp toàn ảnh, hoặc chỉ nhận cỡ cố định có thể bị coi là sai rồi âm thầm chạy bằng CPU. Sau khi chạy, xem `net.device`: chuỗi rỗng nghĩa là CPU. Sửa cách so cho hợp với mạng mới, không bỏ bước so.
- **Bộ nhớ:** `engine.py` giữ tới 8 mô hình đã chuẩn bị. Với mô hình hàng trăm MB, phải đo RAM và giới hạn lại.
- **Ghép ô:** phần viền lấy dư phải đủ cho tầm nhìn của mạng, nếu không sẽ lộ đường nối. So kết quả chia ô với chạy cả ảnh.

Mô hình vẽ thêm chi tiết (khuôn mặt, kết cấu) có thêm các luật sau:

- Mặc định tắt. Tự động không được chọn khi chủ dự án chưa duyệt.
- Giao diện nói rõ là chi tiết do AI đoán, không dùng để nhận mặt hay đọc chữ. Không hứa "giữ đúng mặt thật".
- Không tìm thấy khuôn mặt thì trả lại đúng ảnh gốc. Thử cả tượng, tranh, mặt nghiêng, mặt đeo kính và nhiều mặt trong một ảnh.
- Mô hình khử rung phải thử với ảnh chân dung đêm: bộ lọc cũ từng làm rạn cả khuôn mặt (`docs/NGHIEN-CUU.md` mục 7).

## Thêm một cách xử lý

Khai báo cách xử lý mới ở các chỗ sau:

1. `srlab/image/restore.py`: `METHODS` và nhánh trong `restore_image()`. Chỉ thêm vào `RESTORATION_METHODS` nếu đo được bằng PSNR.
2. `srlab/image/recommendations.py`: nhãn trong `LABELS`.
3. `web/main.js`: tên và mô tả. Thêm vào `presets` nếu nút nằm ở nhóm chính, không thì nút nằm trong nhóm nâng cao. Thêm vào `excludeBenchmark` nếu không đo bằng PSNR.
4. Nếu dùng được trước khi phóng: `FIRST_STEPS` trong `srlab/server/app.py`, `firstSteps` trong `web/main.js`, ô chọn `#first` trong `web/index.html`.
5. Một tệp test riêng, cùng bảng chế độ trong `README.md`.

Các test chạy qua toàn bộ `METHODS`, nên cách mới phải qua hai phép thử có sẵn:

- `tests/test_restore_api.py` cấm `cv.resize` ở 1× trên một ảnh không có mặt người.
- `tests/test_area.py` đòi kết quả khi chọn vùng giống hệt khi xử lý cả ảnh. Bước phân tích cần nhìn cả ảnh thì đặt trong `runtime.aside()`.

## Kiểu viết mã

- Chú thích và docstring bằng tiếng Anh, ngắn, nói lý do. Chữ trên giao diện và thông báo lỗi bằng tiếng Việt, nói rõ người dùng nên làm gì.
- Theo kiểu của tệp đang sửa. Không định dạng lại cả tệp, không đổi tên biến ngoài phần đang làm.
- Giữ kiểu xuống dòng của từng tệp: một số tệp là CRLF, còn lại là LF. Xem bằng `git ls-files --eol`.
- Trang web dùng JavaScript thường, không có framework hay bước build. Các tệp trong `web/` dùng chung tên toàn cục, và `main.js` nạp trước. Tệp JS mới cần thẻ `<script>` trong `index.html` và tên trong route của `srlab/server/app.py`.
- Đổi giao diện thì xem cả cỡ điện thoại dọc, điện thoại ngang và máy tính.

## Lệnh

Chạy trong thư mục dự án, bằng PowerShell.

```powershell
# Mở tool để thử, không đụng tới cổng 7860
.venv\Scripts\python.exe app.py --port 7861 --output "$env:TEMP\sr-lab-thu"

# Một tệp test
.venv\Scripts\python.exe -m unittest discover -s tests -p test_tone.py

# Toàn bộ test Python, khoảng 6 phút
.venv\Scripts\python.exe -m unittest discover -s tests

# Test trang trên điện thoại giả lập, khoảng 2 phút, cần Node 22 và Edge hoặc Chrome
node --test tests/browser/phone.test.mjs
```

Trước khi báo xong, cả hai bộ test đều phải đạt hết.
