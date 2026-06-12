"""
history.py — Quản lý lịch sử báo cáo
══════════════════════════════════════
Lưu / tải báo cáo vào thư mục reports/ dưới dạng JSON.
Không cần DB — hoạt động offline, portable.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

REPORTS_DIR = Path("reports")


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _slug(text: str, max_len: int = 40) -> str:
    """Chuyển topic thành chuỗi an toàn cho tên file."""
    s = re.sub(r"[^\w\s-]", "", text.lower())
    s = re.sub(r"[\s_-]+", "_", s).strip("_")
    return s[:max_len]


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def save_report(topic: str, results: dict, elapsed: float) -> str:
    """
    Lưu kết quả nghiên cứu.
    Trả về đường dẫn file đã lưu.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_{_slug(topic)}.json"
    data = {
        "topic":      topic,
        "elapsed":    round(elapsed, 1),
        "created_at": datetime.now().isoformat(),
        **{k: v for k, v in results.items() if k != "raw_log"},  # bỏ raw log cho gọn
    }
    filepath = REPORTS_DIR / filename
    filepath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(filepath)


def list_reports(limit: int = 20) -> list[dict]:
    """
    Trả về danh sách báo cáo đã lưu, mới nhất trước.
    Mỗi mục: filename, topic, created_at, model, word_count.
    """
    if not REPORTS_DIR.exists():
        return []

    files = sorted(REPORTS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
    result = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            result.append({
                "filename":   f.name,
                "topic":      data.get("topic", "(không có tiêu đề)"),
                "created_at": data.get("created_at", ""),
                "model":      data.get("model", "—"),
                "word_count": len(data.get("report", "").split()),
                "used_search": data.get("used_search", False),
                "elapsed":    data.get("elapsed", 0),
            })
        except Exception:
            pass
    return result


def load_report(filename: str) -> dict | None:
    """Tải lại một báo cáo theo tên file."""
    filepath = REPORTS_DIR / filename
    if not filepath.exists():
        return None
    try:
        return json.loads(filepath.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_report(filename: str) -> bool:
    """Xóa một báo cáo. Trả về True nếu thành công."""
    filepath = REPORTS_DIR / filename
    try:
        filepath.unlink()
        return True
    except Exception:
        return False


def report_to_html(report_md: str, topic: str, model: str = "", elapsed: float = 0) -> str:
    """
    Chuyển báo cáo Markdown sang HTML có thể in / lưu.
    Dùng thư viện `markdown` nếu cài sẵn, fallback về
    HTML đơn giản nếu không có.
    """
    created = datetime.now().strftime("%d/%m/%Y %H:%M")
    try:
        import markdown as md_lib
        html_body = md_lib.markdown(
            report_md,
            extensions=["tables", "fenced_code", "nl2br"],
        )
    except ImportError:
        # Fallback: escape và bọc trong <pre>
        html_body = f"<pre style='white-space:pre-wrap'>{report_md}</pre>"

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{topic}</title>
  <style>
    body{{font-family:'Segoe UI',sans-serif;max-width:860px;margin:40px auto;
          padding:0 24px;line-height:1.75;color:#1a1a2e;background:#fafaf8}}
    h1{{font-size:1.7rem;color:#1a1a2e;border-bottom:2px solid #2d3561;padding-bottom:8px}}
    h2{{font-size:1.25rem;color:#2d3561;border-bottom:1px solid #e0e0e0;padding-bottom:6px;margin-top:2rem}}
    h3{{font-size:1.05rem;color:#2d3561}}
    blockquote{{border-left:4px solid #2d3561;padding-left:1rem;color:#555;margin:1rem 0}}
    table{{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.93rem}}
    th,td{{border:1px solid #ddd;padding:8px 12px;text-align:left}}
    th{{background:#f0f2f8;font-weight:600}}
    tr:nth-child(even){{background:#fafafa}}
    code{{background:#f0f2f8;padding:2px 6px;border-radius:3px;font-family:monospace;font-size:.88em}}
    pre code{{display:block;padding:1rem;overflow-x:auto}}
    a{{color:#2d3561}}
    .meta{{font-size:.78rem;color:#888;margin-top:2rem;padding-top:.75rem;border-top:1px solid #e0e0e0}}
    @media print{{body{{max-width:100%;margin:10mm 15mm}}}}
  </style>
</head>
<body>
{html_body}
<div class="meta">
  Tạo bởi <strong>CrewAI Research Agent v3</strong> — {created}
  {f' · Model: {model}' if model else ''}
  {f' · Thời gian: {elapsed:.0f}s' if elapsed else ''}
</div>
</body>
</html>"""
