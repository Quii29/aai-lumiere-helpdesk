# Lumière Helpdesk Agent

Hệ thống trợ lý AI chăm sóc khách hàng cho thương hiệu thời trang và giày dép **Lumière** (sneaker, loafer, áo sơ mi linen, blazer, quần tây với các biến thể size và màu sắc).

Dự án được xây dựng bằng **LangChain** kết hợp endpoint LLM tương thích OpenAI (`Qwen-27B`), thiết kế với lớp điều phối (harness) chặt chẽ gồm phân loại ý định có cấu trúc, bộ công cụ tra cứu chỉ đọc, giới hạn ngân sách bước và phát hiện lặp.

## 5 loại yêu cầu khách hàng thường gặp

| STT | Mã `intent` | Mô tả nghiệp vụ | Ví dụ câu hỏi của khách hàng |
| --- | --- | --- | --- |
| 1 | `order_tracking` | Tra cứu trạng thái đơn hàng, đơn vị vận chuyển và thời gian giao dự kiến | "Kiểm tra giúp mình đơn LUM-1002 đặt bằng SĐT 0909123456 đang ở đâu rồi?" |
| 2 | `inventory_check` | Kiểm tra tình trạng tồn kho sản phẩm theo tên/mã SKU, size và màu sắc | "Đôi Sneaker Lumière Blanc màu trắng size 42 còn hàng không shop?" |
| 3 | `return_exchange` | Hỏi chính sách hoặc yêu cầu đổi size, đổi trả sản phẩm, hoàn tiền | "Mình muốn đổi áo sơ mi từ size M sang size L thì chính sách như thế nào?" |
| 4 | `complaint_ticket` | Khiếu nại sự cố đơn hàng (giao nhầm, thiếu hàng, lỗi sản phẩm) và yêu cầu tạo phiếu hỗ trợ | "Đơn của mình bị giao thiếu một chiếc vớ, nhờ shop hỗ trợ tạo phiếu kiểm tra." |
| 5 | `general_inquiry` | Hỏi thông tin chung như giờ mở cửa, địa chỉ cửa hàng, hướng dẫn chọn size hoặc ưu đãi | "Cửa hàng Lumière ở TP.HCM mở cửa đến mấy giờ và có bảng quy đổi size giày không?" |

## Cấu hình & Cài đặt

1. Tạo file `.env` từ mẫu `.env.example` và điền khóa API của bạn:

   ```bash
   cp .env.example .env
   ```

   Các biến môi trường sử dụng:
   - `OPENAI_BASE_URL`: URL endpoint tương thích OpenAI
   - `OPENAI_API_KEY`: Khóa API xác thực
   - `OPENAI_MODEL`: Tên model sử dụng (mặc định `Qwen-27B`)

2. Cài đặt các thư viện cần thiết bằng `uv`:

   ```bash
   uv sync
   ```

## Chạy thử & Kiểm thử

- Chạy toàn bộ bộ test offline (không cần API key):

  ```bash
  uv run pytest -v
  ```

- Chạy 3 câu hỏi mẫu với LLM và lưu kết quả vào `runs/buoi1.txt`:

  ```bash
  uv run python scripts/run_samples.py
  ```
