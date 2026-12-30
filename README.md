# SR Lab v4 · Phục hồi ảnh 1×, phóng ảnh tới ×4 hoặc vừa 4K, phóng video ×2/×4

Hai tab **Ảnh | Video** nằm trên đầu trang; phần tab Video ở [bên dưới](#tab-video-video-super-resolution).

Tab Ảnh có hai chế độ, chọn ở mục **Cỡ ảnh**. **Giữ 1×** phục hồi ảnh ở nguyên kích thước: 320 × 240 vẫn là 320 × 240. **Phóng ×1,5 / ×2 / ×3 / ×4** hoặc **Vừa 4K** là Super Resolution thật: 320 × 240 phóng ×4 thành 1280 × 960, với điểm ảnh mới do Real-ESRGAN dự đoán. Mức xem 100%, 200% hay 400% chỉ đổi cách nhìn, không đổi tệp. Ứng dụng chạy trên máy bạn (mô hình AI dùng GPU Intel nếu có, không thì dùng CPU); sau khi cài thư viện, không cần mạng để xử lý, không tải ảnh lên bên thứ ba.

## Cài và chạy

1. Tắt SR Lab cũ bằng Ctrl+C. Giải nén v4 vào **thư mục mới**.
2. Cài Python 3.12 x64 và Python Launcher nếu chưa có. Trên Windows, chạy **`START-WINDOWS.bat`** rồi mở http://127.0.0.1:7860.
3. Trên Linux/macOS (máy Mac cần chip Apple Silicon): `python3.12 -m venv .venv`, `.venv/bin/python -m pip install -r requirements-lock.txt`, `.venv/bin/python app.py`.
4. Bấm **Chọn ảnh**, để **Tự động** hoặc chọn một cách xử lý, rồi bấm chạy. Kéo vạch trên ảnh để so Trước/Sau, xem lại ở 100% trước khi tải. Nút dấu hỏi ở đầu trang mở hướng dẫn chia theo từng việc. **Lưu dạng** chọn PNG (nguyên chất lượng) hoặc JPG (nhẹ hơn). Khi ảnh đã tốt, **0% là điểm đối chứng**: nhận lại pixel nguồn sau giải mã và xoay EXIF, không ép dùng bộ lọc.

## Dùng từ điện thoại

Điện thoại Android hoặc iPhone mở tool bằng trình duyệt, còn máy tính vẫn làm phần xử lý. Hai máy nối với nhau qua [Tailscale](https://tailscale.com), một mạng riêng chỉ gồm thiết bị của bạn, nên dùng được cả khi ra khỏi nhà. **Máy tính phải bật, không ngủ và đang chạy tool.**

Cài một lần:

1. Cài [Tailscale](https://tailscale.com/download) trên máy tính và điện thoại, đăng nhập **cùng một tài khoản**.
2. Trên máy tính, mở PowerShell mới và chạy `tailscale serve --bg 7860`. Lần đầu, lệnh có thể đưa một đường dẫn để bật HTTPS: mở ra và đồng ý. Tên máy tính sẽ nằm trong danh sách chứng chỉ công khai, nên nếu tên máy có thông tin riêng thì [đổi tên trong Tailscale](https://tailscale.com/docs/how-to/set-up-https-certificates) trước.
3. Lệnh in ra địa chỉ dạng `https://ten-may.tail1234.ts.net`. Mở địa chỉ đó trên điện thoại.
4. Đưa SR Lab ra màn hình chính để mở như một ứng dụng: trên iPhone, dùng Safari, bấm **Chia sẻ** rồi **Thêm vào MH chính**; trên Android, dùng Chrome, mở menu ⋮ rồi **Thêm vào màn hình chính** (hoặc **Cài đặt ứng dụng**). Nếu đã thêm từ trước, xóa biểu tượng cũ rồi thêm lại để có logo mới.

Những lần sau chỉ cần chạy tool trên máy tính và bật Tailscale trên điện thoại. Khi chưa kết nối được, trang nói rõ là không tới được máy tính hay tool chưa chạy, rồi tự mở lại khi có kết nối. Muốn ngắt hẳn: `tailscale serve --https=443 off`.

- **Bố cục:** ảnh nằm trên, thiết lập là hàng năm nút ngay dưới ảnh, mỗi nút ghi giá trị đang chọn; bấm lại nút đang mở để thu gọn và nhường chỗ cho ảnh. Dưới cùng, nút **Chạy** bên trái, nút **Lưu** bên phải. Xoay ngang thì ảnh nằm bên trái, thiết lập bên phải.

| Thao tác trên ảnh | Tác dụng |
|---|---|
| Kéo ngang ở bất kỳ đâu | Dời vạch so trước/sau, không cần trúng nút tròn |
| Giữ ngón tay | Xem ảnh gốc; nhả ra thì thấy trọn kết quả. Mục **Khác** cũng có nút **Xem gốc** |
| Chụm hai ngón, hoặc chạm hai lần | Xem gần; khi đang xem gần, kéo để dời ảnh |
| Chạm một lần | Xem toàn màn hình, chạm lần nữa để thoát |

- **Chỗ đã đổi** (nút dưới ảnh, có cả trên máy tính) làm tối ảnh và tô sáng những chỗ khác ảnh gốc: cam đậm là vừa đủ thấy, vàng rồi gần trắng là đổi nhiều. Giữ ngón tay trên ảnh để xem lại ảnh gốc. Bản đồ chỉ để xem, không nằm trong ảnh lưu. Lưu dạng JPG thì vết nén rất nhẹ cũng được tính. Khi phóng ảnh, bản đồ so với ảnh gốc được phóng không dùng AI, nên cả **Bicubic** cũng sáng khoảng 1–10% ở các cạnh; AI thêm nét thì sáng nhiều hơn.
- **Khi Tự động gần như không đổi ảnh,** tool nói rõ và đưa sẵn nút thử **Ảnh tự nhiên** hoặc **Phóng ×2**. Mức "gần như không đổi" là dưới 10% điểm ảnh lệch từ 6/255 trở lên, hoặc dưới 20% khi Tự động chọn **Sáng & màu** (thường là cảnh đêm).
- **Lưu ảnh:** **Lưu dạng** (mục **Khác**) mặc định là JPG. Trên iPhone, bấm **Lưu ảnh** rồi chọn **Lưu hình ảnh** để ảnh vào ứng dụng Ảnh. Trên Android, **Tải** lưu vào mục Tải về, nút bên cạnh mở bảng chia sẻ.
- **Nhiều ảnh:** chọn nhiều ảnh, bấm **Xử lý cả … ảnh**, xong thì bấm **Lưu … ảnh** để đưa cả lượt về điện thoại. iPhone mở bảng chia sẻ, chọn **Lưu hình ảnh**; danh sách nặng hơn 200 MiB được chia thành nhiều lần bấm. Android tải lần lượt vào mục Tải về, trình duyệt có thể hỏi cho phép tải nhiều tệp. Máy tính cũng giữ một bản.
- **Chia sẻ từ thư viện ảnh (Android):** sau khi cài SR Lab bằng Chrome, chọn một hay nhiều ảnh trong thư viện, bấm **Chia sẻ** rồi chọn **SR Lab**. Nhiều ảnh thì vào danh sách. Trang SR Lab đang mở sẽ được mở lại, nên hãy lưu kết quả trước. Nếu máy tính đang tắt, ảnh chờ trên điện thoại và tự mở khi kết nối được. Safari trên iPhone chưa hỗ trợ cách này, hãy mở SR Lab rồi chọn ảnh.
- **Khóa máy, chuyển ứng dụng hay mất mạng giữa chừng:** máy tính vẫn làm tiếp, và trang tự lấy lại kết quả khi bạn quay lại. Kết quả ảnh lẻ được giữ 15 phút. Tool cũng giữ màn hình sáng khi đang chạy, nếu trình duyệt hỗ trợ. Nếu điện thoại đã đóng hẳn trang (do thiếu bộ nhớ hoặc bạn vuốt bỏ), hãy mở lại trong vòng một giờ: ảnh, thiết lập, danh sách và video đang chạy tự trở lại, danh sách dở dang tự chạy tiếp. Để làm được vậy, trang giữ một bản ảnh của lượt chạy gần nhất trong bộ nhớ trình duyệt; bản này bị xóa khi bạn mở ảnh khác, đóng danh sách, hoặc mở trang sau hơn một giờ. Danh sách bị dừng thì bấm **Xử lý nốt**. Video dài vẫn nên chạy trên máy tính.
- **Ảnh HEIC** được gửi nguyên tệp gốc, không đổi sang PNG hay JPG trước: ảnh 12 MP thường chỉ khoảng 2–3 MB mỗi lần xử lý. iPhone dùng iOS 17 trở lên xem được HEIC ngay; trình duyệt không xem được thì tải thêm một bản JPG để hiện lên màn hình. Ảnh trên 16 MP cũng gửi nguyên tệp, máy tính tự thu nhỏ.
- **Ai mở được:** chỉ thiết bị trong mạng Tailscale của bạn. Đừng dùng `tailscale funnel`, lệnh đó mở ra cả internet; tool từ chối các yêu cầu đi đường này.

## Chọn đúng chế độ

| Ảnh có dấu hiệu… | Bắt đầu với… |
|---|---|
| Ảnh nhỏ, hơi mềm, có cả nhiễu/nén vừa phải | **Phục hồi AI 1×, 45–55%**. Mô hình học sâu xử lý ngay trên lưới gốc. Kéo thấp hơn nếu da, chữ hoặc lá cây trông giả/bệt. **Mức khử nhiễu của AI** để **Tự động** là được: nhẹ với ảnh sạch nhiều vân, mạnh với ảnh mờ hoặc nhiều hạt. |
| Ảnh chat/JPEG bị khối vuông, mảng màu vỡ ô, viền răng bất thường | **Giảm nén AI (DnCNN-3)**, 50–65% khi vết nén nhẹ, khoảng 80% khi thấy rõ ô vuông. Xóa cả lưới nén trên độ sáng lẫn ô vuông màu. Không phải cứ đuôi JPG là cần dùng. |
| Ảnh đêm có hạt, cạnh vẫn rõ | **Khử nhiễu AI (FFDNet)** hoặc cổ điển, khoảng 35–55%. Bắt đầu nhẹ nếu muốn giữ hạt ảnh và tóc. |
| Rung một hướng rõ hoặc mờ mềm đều | **Khử mờ** với đúng kiểu và mức vừa phải. Sai hướng độ dài có thể làm ảnh tệ hơn. Bấm **Ước lượng từ ảnh** để tool tự tìm góc và độ dài vệt rung thẳng. Nếu không đoán được kiểu lỗi, thử **Phục hồi AI** rồi kiểm tra trước/sau, không mặc định sẽ thành công. |
| Ảnh nhỏ nhưng đã sạch, chỉ muốn cạnh rõ hơn | **Làm nét cạnh, 35–50%**. Chỉ tăng tương phản quanh cấu trúc đang có; không phải khôi phục chi tiết biến mất. |
| Ảnh người | **Chân dung**, ưu tiên chuyển tông nhẹ, giữ vân da. Không dựng lại hay thay hình học khuôn mặt. |
| Khuôn mặt nhỏ hoặc bị mờ ở 1× (nâng cao) | **Khuôn mặt AI (CodeFormer 1×, mặc định 55%)** trong mục **Cách khác**. Dò và làm rõ các khuôn mặt nhỏ hoặc mờ; nền ngoài khuôn mặt giữ nguyên từng điểm ảnh, ảnh không có mặt phù hợp giữ nguyên. Chi tiết do AI đoán; màu mắt, tàn nhang, nốt ruồi có thể sai; không dùng để nhận mặt. Cần tự cài `models_local/codeformer.onnx` theo [models/README.md](models/README.md). |
| Ảnh hồ, cây cối, kiến trúc | **Phong cảnh**, cho tương phản cục bộ rõ hơn mà vẫn giới hạn quầng ở cạnh lớn. |
| Mặt bị tối vì ngược sáng hoặc chụp đêm, cả ảnh thiếu sáng | **Nâng vùng tối, 45–70%**. Làm sáng chỗ tối, giữ vùng đang sáng và màu đen; ảnh có hạt thì được khử hạt trước, mức khử tự chọn theo hạt lộ ra sau khi nâng. Giảm xuống nếu áo tối bị xám hoặc ảnh nhạt đi. |
| Ảnh sạch, đủ nét nhưng trông xỉn hoặc nhạt màu | **Sáng & màu, 40–70%**. Chỉnh sáng, tương phản và màu theo từng ảnh, không làm nét hơn. Da người được tăng màu ít hơn, cảnh đêm gần như giữ nguyên. |
| Ảnh chụp chữ bị mờ hoặc phóng số: màn hình, bảng, giấy | **Làm rõ chữ mờ, 55%**. Tự đo độ mờ và cỡ chữ, tách nét dính nhau, bỏ quầng sáng, giữ nền và màu. Thử 40% hoặc 70% nếu nét bị đứt hoặc còn dính. Nét đã dính hẳn thì không lấy lại được, nên đừng dựa vào kết quả để đọc số hay tên. Không dùng cho ảnh người hay phong cảnh. |
| Ảnh điện thoại thiếu sáng, nhiều nhiễu nhẹ ở vùng tối | **Ảnh điện thoại** cân sáng và giảm hạt nhẹ; với nhiễu mạnh, dùng chế độ khử nhiễu riêng. |

## Phóng ảnh ×1,5 đến ×4 hoặc vừa 4K (Super Resolution)

| Cách phóng | Làm gì |
|---|---|
| **Phóng bằng AI** (Real-ESRGAN general-x4v3) | Tạo điểm ảnh mới, đoán thêm cạnh và kết cấu, giảm nhiễu và vết nén, rồi đối chiếu với ảnh gốc để sửa chỗ AI vẽ lệch màu hoặc mất chi tiết. Có thanh **Mức khử nhiễu của AI**. |
| **Chữ & tài liệu** (AI + giữ nét chữ) | Trộn AI với bicubic rồi sửa mạnh tay những nét chữ lệch với ảnh gốc, để chữ ít bị vẽ sai. Dùng cho trang chữ, ảnh chụp màn hình, biển hiệu. |
| **Lanczos**, **Bicubic** | Nội suy, không thêm thông tin. Dùng làm mốc so sánh. |

- **Độ mạnh** trộn giữa bicubic (0%) và AI (100%). Khoảng 50% cân bằng giữa nét và đúng; 100% nét nhất nhưng với ảnh sạch, PSNR thường thấp hơn bicubic.
- **Vừa 4K** đưa cạnh dài về đúng 3840 px và giữ tỉ lệ ảnh, nên ảnh 4:3 thành 3840 × 2880. Dùng được cho ảnh có cạnh dài từ 960 đến 3839 px. Trong danh sách nhiều ảnh, mỗi ảnh có hệ số riêng; ảnh ngoài khoảng đó được báo lỗi và bỏ qua.
- **×1,5, ×3 và Vừa 4K:** AI vẫn phóng ×2 hoặc ×4 rồi thu về đúng cỡ. ×1,5 vì vậy lâu gần như ×2.
- **AI có thể bịa chi tiết.** Trong thử nghiệm, chữ nhỏ bị mờ được vẽ lại thành chữ khác. Không dùng để đọc chữ, biển số hay nhận mặt.
- **Chữ & tài liệu** giảm lỗi đó nhưng không loại bỏ được: phần mềm đọc chữ vẫn sai 5–17% ký tự trong thử nghiệm. Nên để khoảng 50%; ở 0% chế độ này không dùng AI. Với ảnh nhiều nhiễu, kết quả còn hạt nhiều hơn Phóng bằng AI.
- Nút **Phân tích** cho biết ảnh có giống trang chữ hay không. Tường gạch có thể bị nhận nhầm, chữ viết tay thường bị bỏ sót.
- **Trước khi phóng** là bước chạy trên ảnh gốc ngay trước khi phóng, trong cùng một lần bấm:
  - **Tự động** (mặc định) chỉ thêm bước khi thấy rõ ảnh bị rung thẳng, có hạt hoặc là ảnh chụp chữ bị mờ. Mức khử hạt được thử trên vài ô của ảnh rồi chọn vừa đủ, tối đa 80%; hạt mờ hoặc ảnh nhiều vân có thể bị bỏ qua, khi đó hãy tự chọn **Khử nhiễu AI** khoảng 30–45%. Nếu da hoặc vải bị mịn quá, chọn **Phóng luôn**. Dòng kết quả ghi bước đã chạy, ví dụ "Khử mờ (rung 11 px, 30°) → Phóng bằng AI". Tool khử thử trước và bỏ qua nếu kết quả có dấu hiệu gợn sóng. Ảnh rung nhẹ, rung cong, rung lẫn đèn flash hoặc ít chi tiết thường bị bỏ sót; khi đó hãy tự chọn **Khử rung / mờ** rồi bấm **Ước lượng từ ảnh**.
  - **Làm rõ chữ mờ** hợp với ảnh chụp màn hình, bảng, giấy bị mờ. Làm rõ trước rồi mới phóng dễ đọc hơn hẳn so với phóng luôn; chữ vốn nét thì không cần.
  - **Khử nhiễu AI** hợp với ảnh nhiều hạt, **Giảm nén AI** hợp với ảnh nén nặng nhưng cải thiện ít. Ảnh sạch thì chọn **Phóng luôn**: phục hồi thừa làm mất chi tiết.
  - Với danh sách nhiều ảnh, hãy để **Tự động**, vì góc rung chọn tay sẽ áp dụng cho mọi ảnh.
  - Không có **Phục hồi AI** ở đây: nó dùng cùng mạng với bước phóng, chạy hai lần cho kết quả kém hơn.
- Ảnh ra tối đa 40 MP, tức ảnh vào tối đa 10 MP với ×2, 4,4 MP với ×3 và 2,5 MP với ×4; ×1,5 nhận mọi ảnh mở được. Ảnh lớn hơn (điện thoại thường chụp 12 MP) thì dùng [Cắt khung](#cắt-khung) để phóng riêng một phần. Trên máy đã thử (Core Ultra 7 155H, GPU Intel Arc), mỗi megapixel đầu vào mất khoảng 2 giây với ×1,5 và ×2, 3–4 giây với ×3 và ×4; nếu chỉ dùng CPU thì khoảng 6 giây với ×2.
- **Mức khử nhiễu của AI** (cho Phóng bằng AI và Phục hồi AI 1×) mặc định **Tự động**: tool đo hạt, độ mờ và vân của từng ảnh rồi chọn 25, 50, 75 hoặc 100%; phóng trên ×2 thì luôn chọn 100%. Mức đã chọn hiện ở dòng kết quả. Kéo thanh để tự chỉnh, bấm **Tự động** để quay lại: 0–25% giữ lông, vải, cỏ; 100% cho ảnh nhiều hạt hoặc mờ. Khác biệt thấy rõ khi Độ mạnh cao. Vân giữ lại vẫn là phỏng đoán của mô hình.
- **Gợi ý phóng to:** ở Giữ 1×, ảnh có cạnh dài từ 1280 px trở xuống có nút phóng nhanh ngay dưới Cỡ ảnh: ×4 nếu tới 640 px, ×2 nếu lớn hơn.
- Mức xem **400%** để soi từng điểm ảnh. Đổi mức xem vẫn giữ chỗ đang nhìn ở giữa khung.
- Nút **Đo PSNR & SSIM** ở chế độ này thu nhỏ ảnh sạch, phóng lại rồi so với bản gốc.

**Hạt phim** (trong mục **Tệp lưu**, trên điện thoại ở mục **Khác**) thêm hạt như ảnh chụp phim, sau mọi bước khác: dùng được với mọi cách xử lý, mọi mức phóng và cả danh sách ảnh. Mặc định tắt; 20–40% là vừa nhìn. Hạt cùng màu với ảnh, rõ nhất ở vùng sáng vừa, không có ở đen và trắng hẳn, và to theo cỡ ảnh. Đây chỉ là kiểu ảnh, hợp khi ảnh sau khi khử nhiễu hoặc phóng AI trông quá mịn. Hạt làm tệp nặng hơn và làm **Chỗ đã đổi** sáng gần như cả tấm. Với Tô vùng, hạt chỉ nằm trong vùng được tô.

**Gợi ý tự động** xét dấu hiệu thiếu sáng, hạt, độ mờ của cạnh, lưới nén, vùng giống mặt người và kích thước. Ảnh có mặt tối, hoặc cả ảnh thiếu sáng, được chuyển sang Nâng vùng tối; cảnh đèn đêm trên nền trời đen thì giữ nguyên độ sáng. Ảnh có hạt rõ được chuyển sang Khử nhiễu AI; mức khử được thử trên vài ô của ảnh rồi chọn vừa đủ để hạt mất đi, tối đa 80%. Hạt rất nhẹ thì để nguyên, vì khử sẽ làm mất vân thật. Vết nén chỉ được xử lý khi ô vuông đủ rõ để nhìn thấy, bằng Giảm nén AI ở mức 80%; hầu hết ảnh điện thoại và ảnh chat không tới mức đó. Ảnh mờ đều được chuyển sang Phục hồi AI; ảnh mà phần lớn là các hàng chữ bị mờ thì sang Làm rõ chữ mờ. Ảnh rung theo đường thẳng được chuyển sang Khử mờ với góc và độ dài tự ước lượng, nhưng chỉ khi dấu hiệu rõ; ảnh ít chi tiết thường bị bỏ sót, khi đó hãy tự chọn Khử mờ. Ảnh không có lỗi rõ được chuyển sang Sáng & màu ở mức 70%, dù có mặt người hay không; trang chữ và ảnh chụp màn hình chỉ được chỉnh nhẹ, hoặc khử nhiễu theo đúng độ bẩn của nền giấy nếu có hạt hay vết nén, còn ảnh dưới 500 px không thấy mặt người thì dùng Làm nét cạnh. Muốn nhẹ hơn thì kéo giảm độ mạnh. Nó không nhận dạng danh tính, không bao giờ tự chọn **Khuôn mặt AI**, và không biết chắc nguyên nhân mờ. Bạn vẫn quyết định có lưu ảnh hay không. Sáu chế độ v3 còn dùng được.

**Giới hạn:** hỗ trợ PNG/JPEG/HEIC/WebP/BMP tĩnh, tối đa 64 MiB mỗi upload. Ảnh trên 16 MP (tới 110 MP) được thu nhỏ về 16 MP khi mở trên giao diện; phép đo PSNR & SSIM tối đa 4 MP. Ảnh có kênh trong suốt (alpha) luôn xuất PNG để giữ kênh đó; màu gần cạnh trong suốt có thể bị ảnh hưởng bởi pixel lân cận. Trên máy đã thử, Phục hồi AI mất khoảng 0,9–1,4 giây mỗi megapixel, tùy mức khử nhiễu (khoảng 11 giây cho ảnh 12 MP ở mức khử nhiễu 100%, khoảng 17 giây khi dùng mức nhẹ hơn; chỉ dùng CPU: khoảng 5,5 giây mỗi megapixel); giao diện hiện phần trăm và nút Dừng ngắt sau khoảng 1–3 giây. V4 được kiểm thử trên Linux và Windows 11 với Chromium.

## Tô vùng

Dùng khi chỉ một phần ảnh cần sửa, ví dụ khử hạt bầu trời mà giữ nguyên người, hoặc làm rõ một vật.

1. Ở **Giữ 1×**, mở mục **Phạm vi** rồi chọn **Tô vùng**. Thanh công cụ hiện ngay dưới ảnh (trên điện thoại nằm trong mục Phạm vi), phần đã chọn được tô hồng.
2. Đánh dấu vùng:
   - **Chạm chọn:** chạm một chỗ, tool tự lấy những phần cùng màu quanh đó. Chạm thêm để chọn rộng hơn.
   - **Cọ tô** và **Tẩy:** thêm hoặc bỏ bằng tay. **Cỡ** chỉnh độ rộng.
   - **Hoàn tác** (Ctrl + Z), **Đảo vùng** (chọn phần còn lại), **Xóa vùng**.
3. Chọn cách xử lý rồi chạy. Ngoài vùng tô, ảnh giữ nguyên từng điểm ảnh; mép vùng chuyển dần nên không có đường viền cứng.

- **Chỉnh nhiều vùng khác nhau:** sau khi có kết quả, bấm **Chỉnh tiếp**. Kết quả thành ảnh gốc cho bước sau và vùng cũ vẫn còn, nên có thể bấm **Đảo vùng** để xử lý phần còn lại theo cách khác. **Về ảnh gốc ban đầu** bỏ mọi bước đã chỉnh.
- **Muốn phóng ảnh đã chỉnh:** bấm **Chỉnh tiếp** trước, rồi mới chọn mức phóng.
- **Chạm chọn dựa vào màu, không nhận ra vật thể.** Tường cùng màu với da có thể bị chọn lẫn; dùng **Tẩy** để bỏ ra.
- Chỉ dùng cho từng ảnh ở 1×, không dùng cho danh sách nhiều ảnh hay video. Phép đo PSNR & SSIM vẫn tính trên cả ảnh.

## Cắt khung

Dùng khi chỉ cần một người, một vật hay một chi tiết ở xa: tool cắt đúng phần đó từ ảnh gốc rồi phục hồi hoặc phóng, nên nhanh hơn và không vướng giới hạn 40 MP. Ví dụ, một vùng 1081 × 658 px trong ảnh 12 MP phóng ×4 mất khoảng 4–6 giây trên máy đã thử.

1. Mở mục **Phạm vi** rồi chọn **Cắt khung**, ở **Giữ 1×** hay mức phóng nào cũng được. Khung hiện trên ảnh.
2. Kéo khung để dời, kéo góc hoặc cạnh để đổi cỡ, kéo ngoài khung để vẽ khung mới. Phím mũi tên dời từng điểm ảnh, giữ thêm **Shift** thì dời 10 điểm. **Đặt lại khung** đưa khung về giữa ảnh, **Hủy cắt** trở lại cả ảnh.
3. **Khung cắt** ghi kích thước khung, **Cỡ ảnh** ghi kích thước kết quả: khung 600 × 800 phóng ×2 thành 1200 × 1600. Chạy xong, bấm **Sửa khung cắt** để chỉnh lại.

- **Mọi bước chỉ thấy phần trong khung:** Phân tích, Tự động, Trước khi phóng và phép đo PSNR & SSIM. Vì vậy gợi ý có thể khác với khi chạy cả ảnh: phần cắt tối được nâng sáng dù cả ảnh không tối, phần cắt hơi mềm thường được chuyển sang Phục hồi AI.
- **Khác với Tô vùng:** Tô vùng giữ cả ảnh và chỉ sửa phần được tô; Cắt khung bỏ hẳn phần ngoài khung. Mỗi lần chỉ dùng một trong hai. Muốn dùng cả hai, cắt trước, bấm **Chỉnh tiếp**, rồi tô vùng.
- Mỗi cạnh khung cần ít nhất 16 px. Mở ảnh khác hoặc bấm **Chỉnh tiếp** thì khung được bỏ. Tệp gốc không đổi; kết quả giữ độ trong suốt, hồ sơ màu và ngày chụp.
- Khi xem 100% trở lên, kéo ngoài khung là di chuyển ảnh. Trên màn hình cảm ứng, chỉnh bằng góc và cạnh khung.
- Chỉ dùng cho từng ảnh, không dùng cho danh sách nhiều ảnh hay video. Ảnh trên 16 MP được thu nhỏ khi mở, trước khi cắt.

## Xử lý nhiều ảnh cùng lúc

1. Bấm **Chọn ảnh** và chọn nhiều tệp (Ctrl + A để lấy cả thư mục), hoặc kéo thả cả nhóm vào trang. **Danh sách ảnh** hiện ra phía trên khung xem.
2. Chỉnh **Thiết lập** và bấm **Thử trên ảnh đang xem** cho tới khi ưng ý.
3. Bấm **Xử lý cả … ảnh**. Mọi ảnh dùng chung một thiết lập; riêng **Tự động** vẫn chọn cách phù hợp cho từng ảnh.

- **Nơi lưu:** thư mục `SR Lab` trong Tải xuống (Downloads) của Windows, mỗi lượt chạy một thư mục con đặt tên theo ngày giờ. Ảnh gốc giữ nguyên. Muốn lưu chỗ khác: `.venv\Scripts\python.exe app.py --output D:\Anh-da-xu-ly`.
- **Dạng tệp:** chọn ở **Lưu dạng** trong mục **Tệp lưu**, dùng chung cho ảnh lẻ và danh sách. PNG giữ nguyên chất lượng, JPG (chất lượng 95) nhẹ hơn nhiều; nếu định bấm **Chỉnh tiếp** nhiều lần thì nên chọn PNG. Ảnh có vùng trong suốt luôn lưu PNG. Tệp kết quả giữ ngày chụp của ảnh gốc, nhưng bỏ vị trí GPS và thông tin máy ảnh. Ảnh gốc không ghi ngày chụp (thường gặp ở ảnh tải từ ứng dụng chat) thì kết quả cũng không có.
- **Khi đang chạy**, bấm tên ảnh đã xong để so Trước/Sau. **Dừng** giữ lại các ảnh đã lưu; bấm **Xử lý nốt** để chạy tiếp vào cùng thư mục.
- **Ảnh lỗi hoặc quá lớn để phóng** được ghi rõ lý do rồi bỏ qua, các ảnh khác vẫn chạy. Hết dung lượng ổ đĩa thì cả lượt dừng lại.
- Đổi thiết lập thì cả danh sách trở lại trạng thái chờ, vì kết quả cũ không còn khớp. Tệp đã lưu không bị xóa.

## Đổi thiết lập khi đã có kết quả

- **Kết quả cũ vẫn còn** khi bạn đổi cách xử lý, Độ mạnh, hạt phim hay dạng tệp, cả ở tab Video. Trang nhắc "Thiết lập đã đổi. Kết quả đang xem là của lần chạy trước." Kết quả cũ chỉ bị thay khi lần chạy mới xong; bấm **Dừng** hoặc gặp lỗi thì vẫn còn.
- **Kết quả bị xóa** khi mở ảnh khác, đổi **Cỡ ảnh**, đổi vùng tô hoặc khung cắt, hay bấm **Đặt lại thiết lập**. Hãy lưu trước.

## Tab Video (Video Super Resolution)

Mở video, chọn đoạn bằng **Bắt đầu** và **Độ dài** (kéo thanh, gõ số như `1:30`, hoặc bấm **Cả video**), chọn **Giữ 1×** (chỉ khử nhấp nháy ánh sáng), ×2 hoặc ×4 rồi bấm chạy. Kết quả là MP4 (H.264), giữ tiếng, kèm vạch kéo Trước/Sau chạy đồng bộ.

| Cách phóng | Làm gì |
|---|---|
| **AI ghép khung** | Phóng từng khung bằng Real-ESRGAN, căn 2 khung trước và 2 khung sau theo chuyển động rồi ghép lại. Ít nhấp nháy nhất. |
| **AI từng khung** | Chỉ phóng từng khung, tức Image SR lặp lại. Nét tương tự nhưng dễ nhấp nháy. |
| **Bicubic** | Nội suy, dùng làm mốc so sánh. |

- **So sánh nhiều cách** chạy cả ba cách một lượt. Phát chậm 0,25× để thấy nhấp nháy, tạm dừng rồi chọn 100% để soi chi tiết.
- **Khử nhấp nháy ánh sáng** dành cho video có độ sáng nhảy liên tục hoặc sọc sáng tối chạy qua hình: quay dưới đèn LED, đèn huỳnh quang, quay tua nhanh thời gian, phim cũ. Chọn **Giữ 1×** nếu chỉ cần khử, hoặc bật cùng lúc với ×2/×4. Bấm **Thử clip nhấp nháy** để xem ngay. Chỗ đã cháy trắng hoặc đen kịt không lấy lại được chi tiết. Sọc sáng tối **đứng yên** trong hình (ví dụ đèn điện 60 Hz quay ở 30 fps, đèn 50 Hz quay ở 25 fps) không phải nhấp nháy nên vẫn còn. Chỉ bật khi video thật sự nhấp nháy: cảnh toàn mảng màu mịn mà ánh sáng vốn ổn định có thể bị chỉnh sai.
- **Đo PSNR, SSIM & nhấp nháy** lấy tối đa 24 khung, làm xấu rồi phóng lại, xuất được CSV. Nên chọn video nét. Ở **Giữ 1×**, phép đo giả lập đèn nhấp nháy trên tối đa 48 khung rồi khử.
- **Giới hạn:** tệp tối đa 512 MiB, mỗi lần tối đa 10 phút, video ra tối đa 3840 × 2160 (đầu vào tới 1920 × 1080 với ×2, 960 × 540 với ×4), tối đa 60 fps.
- **Chạy đoạn dài:**
  - Thử vài giây trước để chọn thiết lập. Dòng ước tính tự chỉnh theo tốc độ của lần chạy AI vừa xong.
  - Giữ tab trình duyệt mở, vì đóng tab là dừng. Bấm **Dừng** thì bỏ phần đang chạy, kết quả của lần trước vẫn còn. Tab Ảnh phải đợi tới khi xong.
  - Tool ngăn Windows tự ngủ trong lúc chạy; màn hình vẫn có thể tắt. Gập máy hoặc hết pin thì không ngăn được.
  - Tệp kết quả nằm trong thư mục tạm, trên ổ của Windows. Tool chỉ giữ kết quả mới nhất và xóa hết khi tắt (nếu đóng ngang cửa sổ thì xóa ở lần dùng tab Video sau), nên hãy tải về. 10 phút 1280 × 720 phóng ×2 cần chừng 2–3 GB; tool luôn chừa lại 1 GB, nếu thiếu thì không chạy hoặc dừng giữa chừng và báo lý do.
- **Tốc độ** trên Intel Arc của Core Ultra 7 155H, ×2: khoảng 0,2 giây mỗi khung 640 × 360, 0,9 giây mỗi khung 1280 × 720 và 2 giây mỗi khung 1920 × 1080; máy nóng có thể chậm hơn khoảng 1/4, còn máy đang mở nhiều ứng dụng có thể chậm tới khoảng hai lần. Đoạn 10 giây, 30 fps mất khoảng 1 phút (640 × 360), 4,5 phút (1280 × 720) và 10 phút (1920 × 1080); 1 phút video mất khoảng 6 phút (640 × 360), 27 phút (1280 × 720) và 60 phút (1920 × 1080). Chỉ khử nhấp nháy thì chạy bằng CPU, khoảng 0,1 giây mỗi khung 1920 × 1080 và 0,4 giây mỗi khung 4K. Không có GPU Intel (kể cả máy dùng NVIDIA hay AMD) thì tool chạy bằng CPU, cả quá trình chậm hơn khoảng 4 lần.
- **Bộ chạy AI** là OpenVINO: tải thêm khoảng 90 MB, chiếm khoảng 250 MB sau khi cài. Mặc định gói này gửi thống kê sử dụng tới Google Analytics; SR Lab tắt việc đó trước khi nạp gói (`srlab/core/engine.py`) và có test kiểm tra.
- **Định dạng:** MP4, MOV, MKV, WebM, AVI, TS, FLV. Video HDR của điện thoại được đổi về SDR. Định dạng trình duyệt không phát được thì hiện ảnh tĩnh, vẫn xử lý bình thường.
- **AI có thể bịa chi tiết**, giống như với ảnh. Không dùng để đọc biển số hay nhận mặt.

Video được đọc và ghi bằng chương trình ffmpeg đi kèm gói `imageio-ffmpeg`. Bản ffmpeg này theo giấy phép GPLv3 và không nằm trong mã nguồn SR Lab.

## Đo và so chất lượng

- **Đo trên giao diện:** mở mục **Đo chất lượng** và chọn ảnh đủ nét để làm chuẩn (ví dụ `examples/nasa-astronaut.png`). Công cụ tạo lỗi giả lập ở nguyên kích thước, sau đó đo PSNR/SSIM so với ảnh chuẩn. So với hàng **Trước xử lý**. Đừng dùng ảnh đã hỏng làm chuẩn để tuyên bố chất lượng hồi phục trên ảnh đó.
- **Đánh giá nhiều trường hợp:** `python scripts/evaluate_v4.py --json evaluation.json`. Xem `examples/v4-evaluation.json` và [NGHIEN-CUU.md](docs/NGHIEN-CUU.md) để thấy cả mẫu cải thiện và mẫu kém đi. Tông da/màu do bạn ưa thích không được chấm bằng PSNR.
- **Đo tất cả trong một lần:** `.venv\Scripts\python.exe scripts\evaluate_all.py`, mất khoảng 2–6 phút tùy máy bận hay rảnh. Lệnh này đo phục hồi 1×, phóng ×2/×4, video (gồm nhấp nháy), rồi FPS, RAM và bộ nhớ GPU theo từng cỡ khung. Bộ mẫu luôn giống nhau nên so được giữa các lần chạy.
  - Kết quả là một tệp JSON và một tệp CSV trong thư mục `evaluation`, không nằm trong git. Lần đầu đo mỗi phần tự được lưu làm mốc cố định (ghi trong trường `moc`); các lần sau luôn so từng phần với mốc cố định đó chứ không tự đổi mốc. Muốn cập nhật mốc cố định mới thì thêm `--moc`.
  - Ba mã thoát: `0` là ổn, `1` là có số đo chất lượng kém đi hoặc bị mất, `2` là có phần bị lỗi hoặc không so được (0 số đo chung).
  - `--only repair,enlarge,video,speed` để chạy một vài phần; `--compare tệp.json` để so với một tệp cụ thể thay vì mốc cố định.
  - `--photo` và `--video` thêm ảnh, video hoặc cả thư mục của bạn. Ảnh được cắt giữa tối đa 384 px, không thu nhỏ. Muốn theo dõi ảnh riêng qua các lần chạy, hãy chạy một lần với `--photo` và `--moc` để lưu vào mốc cố định, các lần sau đưa lại đúng ảnh đó. **Chỉ dùng ảnh thật nét làm chuẩn:** với một ảnh mờ, AI bị chấm kém bicubic tới 6,5 dB vì nó làm nét hơn "chuẩn".
  - Khi đo tốc độ, đóng bớt ứng dụng và đừng xử lý ảnh cùng lúc. Cỡ nào cần nhiều RAM hơn mức đang trống thì được bỏ qua và ghi rõ lý do. FPS không tính phần đọc và ghi tệp video; cột RAM cao nhất gồm cả lúc chuẩn bị mô hình.
  - Cột `psnr_paper` trong CSV là PSNR theo thang độ chói 16–235 dạng dấu phẩy động mà nhiều bài báo dùng, bỏ viền cố định 8 px (không đổi theo hệ số phóng), luôn cao hơn cột `psnr` 1,32 dB.
- **Chạy kiểm thử:** `.venv\Scripts\python.exe -m unittest discover -s tests -v` (Windows); Linux/macOS dùng `.venv/bin/python`.
- **Kiểm thử trang trên điện thoại giả lập:** `node --test tests/browser/phone.test.mjs`, mất khoảng 1–2 phút. Bộ này mở trang bằng Edge hoặc Chrome không hiện cửa sổ, rồi thử các ca điện thoại khóa máy, mất mạng, đóng trang giữa chừng. Cần Node 22 trở lên; trình duyệt nằm chỗ khác thì đặt đường dẫn vào biến `SR_LAB_BROWSER`. Bước AI được thay bằng thời gian cố định nên bộ này không đo chất lượng ảnh, và nó không thay được việc thử trên iPhone thật.

## Cấu trúc thư mục

```text
app.py, START-WINDOWS.bat   mở tool
srlab/                      toàn bộ mã Python
  core/     engine (chạy mô hình), runtime (tiến độ, nút Dừng), paths (đường dẫn)
  image/    phục hồi 1×, phóng ảnh, Tự động (recommendations), tô vùng, cắt khung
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

Ảnh mẫu *Astronaut*, Eileen Collins/NASA, [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), public domain theo nguồn. ZIP không chứa ảnh riêng của bạn.
