# Comme la plume au vent, femme est volage.

Triển khai local-first cho pipeline chú thích ảnh giải phẫu (`Chi trên`, `Chi dưới`, `Đầu mặt cổ`).

## Bảo đảm an toàn bắt buộc
- Thư mục nguồn (`Chi trên/`, `Chi dưới/`, `Đầu mặt cổ/`) và 2 file PDF Atlas là **chỉ đọc tuyệt đối**.
- Định danh ảnh bằng **POSIX `relative_path` + `SHA-256`**.
- **Giữ nguyên watermark `KYD / ĐHĐN`**: render chữ hoàn toàn ở lề ngoài trái/phải, không vẽ chữ lên vùng ảnh gốc.
- **Stage A2** (SerpApi / Google Lens / external search) đã bị loại bỏ vĩnh viễn.
- **Thực thi đồng bộ từng ảnh** (không Batch API), cô lập lỗi, checkpoint & resume nguyên tử (`CheckpointCorruptedError` bảo vệ file hỏng), khôi phục `max(checkpoint, spend_ledger)` khi chạy lại và `threading.Lock` bảo vệ `BudgetGuard`.
- **Adapter tọa độ tách biệt:** Carbon (`google/gemini-4-carbon`) ≠ Claude (`anthropic/claude-opus-5.6` / `anthropic/claude-sonnet-5.6`), chặn dùng chéo và chặn transform chưa calibrate 5 điểm.
- **QA (`openai/gpt-6.2-sol`)** chỉ kiểm tra, nghiêm cấm sinh hoặc sửa tọa độ.
- **Budget Guard:** mục tiêu/cảnh báo `$5.00`, dự phòng `$5.00`, **hard cap `$10.00`** (USD). Mọi tác vụ trả phí đều **fail-closed** nếu chưa có phê duyệt rõ ràng và `OPENROUTER_API_KEY`.
- Thư mục chứa file lỗi / không hợp lệ / quarantine: `an_idiot_sandwich/`.

## Cấu trúc module (`src/anatomy_pipeline/`)
- `p.a.i.m.o.n.py` — Pipeline runner (nạp qua `importlib.util.spec_from_file_location` bằng `anatomy_pipeline.load_paimon()`)
- `blitzkrieg.py` — CLI entry point (`python -m anatomy_pipeline.blitzkrieg`)
- `match_found.py` — Search plan & pilot selector
- `kim_jong_un.py` — Configuration loader (`config/spec.yaml`, hỗ trợ ghi đè đường dẫn nguồn qua biến môi trường `ANATOMY_PROJECT_ROOT`)
- `see_you_again.py` — Atomic checkpoint & resume
- `pokeball.py` — Atomic cache
- `icbm.py` — Coordinate adapters & calibration checks
- `quill_of_acceptance_and_book_of_admittance.py` — Source image identity & inventory verification
- `sorting_hat.py` — PDF classifier
- `baba_vanga.py` — Cost estimator
- `gordon_ramsay.py` — Pydantic schemas & strict response validation
- `budget.py` — Budget guard & spend ledger
- `atlas_index.py` — SQLite FTS5 Atlas index
- `calibration_service.py`, `llm_client.py`, `renderer.py`, `stages.py`, `terminology.py`, `visual_retrieval.py`, `__init__.py`

## Thiết lập môi trường PowerShell
```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "src"
# Trỏ tới thư mục chứa dữ liệu nguồn (chỉ đọc) của bạn:
$env:ANATOMY_PROJECT_ROOT = "<path-to-your-data-root>"
$py = "python"
```

## Các lệnh CLI cục bộ (0 USD, không gọi API)
```powershell
# 1. Xác minh ảnh nguồn & SHA-256
& $py -m anatomy_pipeline.blitzkrieg verify-inputs

# 2. Quét/phân loại PDF & dựng chỉ mục SQLite FTS5 (pages_fts + toc_fts)
& $py -m anatomy_pipeline.blitzkrieg index-pdfs
# Dựng lại toàn bộ nếu thêm PDF mới:
& $py -m anatomy_pipeline.blitzkrieg index-pdfs --rebuild

# 3. Tra cứu cục bộ cả 2 Atlas
& $py -m anatomy_pipeline.blitzkrieg search-atlas "deltoid" --limit 5
& $py -m anatomy_pipeline.blitzkrieg search-atlas "vai" --limit 5
& $py -m anatomy_pipeline.blitzkrieg search-atlas "shoulder deltoid capsule" --mode or --limit 5

# 4. Kiểm tra độ phủ truy vấn cho toàn bộ ảnh
& $py -m anatomy_pipeline.blitzkrieg check-retrieval --out ".\an_idiot_sandwich\retrieval_check_73.json"

# 5. Xem trạng thái tổng thể dự án (không lộ API key)
& $py -m anatomy_pipeline.blitzkrieg status

# 6. Dự toán chi phí Pilot (5 ảnh) & Full (73 ảnh)
& $py -m anatomy_pipeline.blitzkrieg estimate-cost

# 7. Test render offline
& $py -m anatomy_pipeline.blitzkrieg render-sample --image "Chi dưới/Cangchan15.jpg" --labels 18

# 8. Dry-run preflight (0 USD)
& $py -m anatomy_pipeline.blitzkrieg calibrate --dry-run
& $py -m anatomy_pipeline.blitzkrieg run-pilot --dry-run
& $py -m anatomy_pipeline.blitzkrieg run-full --dry-run

# 9. Chạy toàn bộ pytest
pytest -v
```

## Các lệnh có phí (bị khóa — chỉ chạy khi người dùng phê duyệt riêng từng bước)
```powershell
# Yêu cầu đặt $env:OPENROUTER_API_KEY trước.
# Bước 1: Hiệu chuẩn 5 điểm (khuyến nghị cả Sonnet 5.6 để fallback hoạt động hợp lệ)
& $py -m anatomy_pipeline.blitzkrieg calibrate `
  --models google/gemini-4-carbon anthropic/claude-opus-5.6 anthropic/claude-sonnet-5.6 `
  --i-approve-paid-calibration

# Bước 2: Chạy Pilot 5 ảnh
& $py -m anatomy_pipeline.blitzkrieg run-pilot --i-approve-paid-pilot

# Bước 3: Chỉ sau khi người dùng đã xem và chấp nhận kết quả Pilot
& $py -m anatomy_pipeline.blitzkrieg accept-pilot --i-accept-pilot-results

# Bước 4: Chạy Full 73 ảnh (chỉ khi đã có phê duyệt riêng biệt)
& $py -m anatomy_pipeline.blitzkrieg run-full --i-approve-paid-full-run
```
