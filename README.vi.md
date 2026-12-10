# 🤖 sameGPT — Bot AI Đa Model trên Discord

🌐 **Ngôn ngữ:** [English](README.md) | **Tiếng Việt**

Bot trợ lý hỏi đáp AI đa năng trên Discord viết bằng Python (`discord.py`), hỗ trợ xoay vòng tự động qua nhiều nhà cung cấp miễn phí (**Google Gemini / Gemma 4**, **Groq**, **OpenRouter**) và tối ưu hóa bộ nhớ để chạy 24/7 trên các gói hosting miễn phí (512MB RAM).

---

## ✨ Tính năng chính

* **Tự động xoay vòng đa model (`!model auto`):** Tự động luân chuyển qua các bể hạn mức độc lập của **Gemini / Gemma 4** → **Groq** → **OpenRouter** khi gặp giới hạn lượt gọi (`429`), quá tải máy chủ (`503`) hoặc phản hồi chậm mà không làm gián đoạn cuộc trò chuyện.
* **Tìm kiếm thời gian thực & Đọc trang web:** Tự động cập nhật ngày giờ hiện tại (`GMT+7`), tìm kiếm thông tin mới qua DuckDuckGo Lite + Wikipedia API và trích xuất nội dung từ đường dẫn URL người dùng gửi.
* **Đa phương thức (Multimodal):** Đọc và phân tích trực tiếp hình ảnh, tệp PDF, âm thanh và các tệp mã nguồn/văn bản (tối đa `15MB`) ngay trên RAM.
* **Nhập vai nhân vật (`!person`):** Thay đổi phong cách giao tiếp, xưng hô và tính cách linh hoạt theo bất kỳ nhân vật nào.
* **Định dạng chuẩn Discord:** Tự động chuyển ký hiệu toán học LaTeX (`$...$`) sang ký tự Unicode thuần (`²`, `×`, `≤`, `√`...) và tự chia nhỏ tin nhắn dài dưới `1950` ký tự.

---

## 💬 Danh sách lệnh trên Discord

| Lệnh | Chức năng | Quyền hạn |
| :--- | :--- | :--- |
| `@Bot <câu hỏi>` hoặc **nhắn DM** | Hỏi đáp, giải bài tập, phân tích ảnh, PDF, file code hoặc tóm tắt link web | Mọi người |
| `!help` | Xem hướng dẫn sử dụng nhanh và model đang hoạt động | Mọi người |
| `!person <tên nhân vật>` | Bật chế độ nhập vai nhân vật (gõ `!person` để xem vai hiện tại) | Mọi người |
| `!person reset` | Tắt chế độ nhập vai, đưa bot về trợ lý mặc định | Mọi người |
| `!reset` | Xóa lịch sử hội thoại của kênh hoặc khung DM hiện tại | Mọi người |
| `!model` | Xem trạng thái các model trong vòng xoay và danh sách lệnh tắt | Mọi người |
| `!model auto` | Bật lại chế độ tự động xoay vòng đa model | Chỉ `OWNER_ID` |
| `!model <tên_tắt>` | Ghim cứng một model cụ thể (VD: `lite`, `gemma`, `gemma26`, `flash`, `hydrogen`, `gpt120`, `qwen`, `llama`, `ultra`, `or`) | Chỉ `OWNER_ID` |

---

## 🛠️ Hướng dẫn tự cài đặt (Self-Host)

### Bước 1: Tạo Bot trên Discord
1. Truy cập [Discord Developer Portal](https://discord.com/developers/applications) → bấm **New Application** và đặt tên cho bot.
2. Vào mục **Bot** ở menu bên trái:
   * Bấm **Reset Token** để lấy chuỗi `DISCORD_TOKEN`.
   * Kéo xuống phần **Privileged Gateway Intents** và bật công tắc **Message Content Intent** → bấm **Save Changes**.
3. Vào mục **OAuth2 → URL Generator**:
   * Tích chọn **`bot`** và **`applications.commands`**.
   * Ở bảng **Bot Permissions**, tích chọn: `View Channels`, `Send Messages`, `Send Messages in Threads`, `Read Message History`, `Attach Files`.
   * Copy đường dẫn tạo ra ở cuối trang để mời bot vào server Discord của bạn.

### Bước 2: Lấy API Key miễn phí & Discord ID
1. **Gemini API Key (Bắt buộc):** Truy cập [Google AI Studio](https://aistudio.google.com/apikey) → tạo và sao chép khóa `GEMINI_API_KEY` *(dùng chung cho cả Gemini và Gemma 4)*.
2. **Groq API Key (Khuyên dùng — miễn phí):** Truy cập [Groq Console](https://console.groq.com/keys) → tạo khóa `GROQ_API_KEY` để mở khóa thêm các model tốc độ cao (`gpt-oss-120b`, `qwen3.8-27b`, `llama-3.3-70b`).
3. **OpenRouter API Key (Tùy chọn — miễn phí):** Truy cập [OpenRouter Keys](https://openrouter.ai/settings/keys) → tạo khóa `OPENROUTER_API_KEY` để bổ sung lớp dự phòng cuối cùng.
4. **Lấy `OWNER_ID`:** Mở Discord → **Cài đặt người dùng (User Settings) → Nâng cao (Advanced)** → bật **Chế độ nhà phát triển (Developer Mode)** → chuột phải vào tên tài khoản của bạn → **Sao chép ID người dùng (Copy User ID)**.

### Bước 3: Cấu hình biến môi trường (`.env`)
Sao chép `.env.example` thành `.env` và điền các giá trị của bạn:

```env
DISCORD_TOKEN=your_discord_bot_token_here
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
OWNER_ID=your_discord_user_id_here
```
*(Nếu không dùng Groq hoặc OpenRouter, bạn có thể để trống 2 dòng đó — bot sẽ tự động bỏ qua và chỉ chạy các nguồn đã nạp key).*

---

## 🚀 Chạy Bot

### Cách 1: Chạy trực tiếp trên máy tính (Windows / Linux / macOS)
Yêu cầu cài sẵn **Python 3.10+**:

```bash
git clone [https://github.com/SmolSame/sameGPT.git](https://github.com/SmolSame/sameGPT.git)
cd sameGPT
python -m venv venv

# Kích hoạt môi trường ảo:
# - Linux/macOS: source venv/bin/activate
# - Windows:     venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

### Cách 2: Treo 24/7 miễn phí trên Wispbyte
1. Tạo một server Python mới trên Wispbyte, chọn Docker Image **Python 3.11** và đặt **App py file** là `main.py`.
2. Tải lên 2 tệp `main.py` và `requirements.txt` vào mục **Files** (hoặc liên kết trực tiếp với repository GitHub trong mục **Startup**).
3. Vào **Configuration → Environment → `/.env`**, dán toàn bộ nội dung tệp `.env` của bạn vào rồi bấm **Save**.
4. Sang tab **Console** và bấm **Start** để khởi chạy bot.