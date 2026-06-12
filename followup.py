"""
followup.py — Follow-up Q&A dùng direct LLM call
══════════════════════════════════════════════════
v5 — Smart Chat Mode:
  - detect_question_mode(): phân loại câu hỏi → "report" | "general" | "mixed"
    bằng keyword scoring nhẹ, không tốn thêm LLM call.
  - answer():
      · mode="report"  → chuyên gia phân tích báo cáo (như cũ)
      · mode="general" → AI assistant thông minh (không cần báo cáo)
      · mode="mixed"   → kết hợp: dùng báo cáo làm context phụ,
                         trả lời câu hỏi tổng quát
  - answer_standalone(): trả lời khi chưa có báo cáo nào (empty state)
  - Tất cả đều hỗ trợ conversation history nhiều lượt.
"""

from __future__ import annotations

import os
import re
import logging
from typing import Sequence

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Smart context extraction (TF-IDF nhẹ, không deps)
# ─────────────────────────────────────────────────────────────────

def _score_paragraph(para: str, q_words: set[str]) -> float:
    words = set(para.lower().split())
    if not words:
        return 0.0
    overlap = len(q_words & words)
    return overlap / (1 + len(words) ** 0.5)


def extract_context(report: str, question: str, max_chars: int = 5500) -> str:
    """
    Trích xuất đoạn văn liên quan nhất từ báo cáo.
    Luôn giữ summary đầu + kết luận cuối, ưu tiên đoạn khớp keyword.
    """
    if len(report) <= max_chars:
        return report

    paragraphs = [p.strip() for p in report.split("\n\n") if p.strip()]
    if not paragraphs:
        return report[:max_chars]

    q_words = set(question.lower().split())
    n = len(paragraphs)

    scored: list[tuple[float, int, str]] = []
    for i, para in enumerate(paragraphs):
        base_score = _score_paragraph(para, q_words)
        if i < 3 or i >= n - 4:
            base_score += 0.5
        if para.startswith("#"):
            base_score += 0.2
        scored.append((base_score, i, para))

    scored.sort(key=lambda x: -x[0])

    selected: list[tuple[int, str]] = []
    total_chars = 0
    for _, idx, para in scored:
        if total_chars + len(para) + 4 > max_chars:
            continue
        selected.append((idx, para))
        total_chars += len(para) + 4

    selected.sort(key=lambda x: x[0])
    return "\n\n".join(p for _, p in selected)


# ─────────────────────────────────────────────────────────────────
# Question mode detector — không dùng LLM, pure heuristic
# ─────────────────────────────────────────────────────────────────

# Từ khóa chỉ rõ câu hỏi liên quan đến báo cáo hiện tại
_REPORT_KEYWORDS = {
    "báo cáo", "report", "nghiên cứu", "phân tích", "kết quả",
    "số liệu", "dữ liệu", "bài viết", "nội dung", "ở trên",
    "bên trên", "theo báo cáo", "theo nghiên cứu", "đã đề cập",
    "tóm tắt", "tổng hợp", "trong bài", "tài liệu này",
    "đề tài", "chủ đề", "topic",
}

# Từ khóa chỉ rõ câu hỏi hoàn toàn không liên quan đến báo cáo
_GENERAL_KEYWORDS = {
    # Lập trình
    "code", "python", "javascript", "sql", "lập trình", "debug",
    "function", "class", "api", "error", "exception", "bug",
    "framework", "library", "install", "pip", "npm",
    # Toán / Khoa học
    "tính", "công thức", "phương trình", "đạo hàm", "tích phân",
    "xác suất", "thống kê", "giải", "bài toán",
    # Ngôn ngữ / Viết
    "dịch", "translate", "grammar", "ngữ pháp", "viết lại",
    "sửa lỗi chính tả", "paraphrase", "tóm tắt đoạn văn",
    # Cuộc sống / Hỏi đáp chung
    "nấu ăn", "công thức nấu", "du lịch", "thời tiết",
    "sức khỏe", "bệnh", "thuốc", "tập thể dục",
    "phim", "nhạc", "sách", "game", "tin tức",
    "hỏi", "giải thích", "là gì", "như thế nào",
    "tại sao", "khi nào", "ở đâu", "ai là",
    # Câu chào / meta
    "xin chào", "hello", "hi", "cảm ơn", "thanks",
    "bạn là ai", "bạn có thể", "giúp tôi",
}


def detect_question_mode(
    question: str,
    topic: str,
    has_report: bool,
) -> str:
    """
    Phân loại câu hỏi thành 3 mode:
      "report"  — liên quan trực tiếp đến báo cáo/topic
      "general" — hoàn toàn không liên quan, hỏi AI thuần túy
      "mixed"   — có thể liên quan một phần (mặc định khi uncertain)

    Logic:
      1. Nếu không có báo cáo → luôn "general"
      2. Nếu question chứa từ khoá report → "report"
      3. Nếu question chứa từ khoá general → "general"
      4. Nếu topic words xuất hiện trong question → "report"
      5. Mặc định → "mixed" (dùng báo cáo làm context phụ)
    """
    if not has_report:
        return "general"

    q_lower = question.lower()

    # Kiểm tra explicit report keywords
    report_hits = sum(1 for kw in _REPORT_KEYWORDS if kw in q_lower)
    general_hits = sum(1 for kw in _GENERAL_KEYWORDS if kw in q_lower)

    if report_hits > 0 and general_hits == 0:
        return "report"

    # Kiểm tra topic words trong question
    if topic:
        topic_words = {w for w in topic.lower().split() if len(w) > 3}
        topic_hits = sum(1 for w in topic_words if w in q_lower)
        if topic_hits >= 2:
            return "report"

    if general_hits > report_hits and general_hits >= 2:
        return "general"

    # Câu hỏi rất ngắn và không rõ context → general
    if len(question.strip().split()) <= 4 and report_hits == 0:
        return "general"

    return "mixed"


# ─────────────────────────────────────────────────────────────────
# API key helper
# ─────────────────────────────────────────────────────────────────

def _set_api_key(model: str, api_key: str) -> None:
    if not api_key:
        return
    provider = model.split("/")[0].lower()
    if provider == "gemini":
        os.environ["GEMINI_API_KEY"] = api_key
    elif provider == "openai":
        os.environ["OPENAI_API_KEY"] = api_key
    elif provider == "anthropic":
        os.environ["ANTHROPIC_API_KEY"] = api_key


# ─────────────────────────────────────────────────────────────────
# System prompts theo mode
# ─────────────────────────────────────────────────────────────────

def _build_system_prompt(
    mode: str,
    topic: str,
    context: str,
) -> str:
    if mode == "report":
        return (
            f"Bạn là chuyên gia phân tích đã đọc kỹ báo cáo nghiên cứu về '{topic}'.\n"
            "Trả lời câu hỏi dựa trên nội dung báo cáo. Trích dẫn số liệu cụ thể khi có.\n"
            "Nếu thông tin không có trong báo cáo, nói rõ và bổ sung từ kiến thức chung.\n"
            "Trả lời bằng tiếng Việt, Markdown formatting, 100–400 từ.\n\n"
            f"--- NỘI DUNG BÁO CÁO ---\n{context}\n--- HẾT BÁO CÁO ---"
        )

    elif mode == "general":
        return (
            "Bạn là AI assistant thông minh, am hiểu rộng về nhiều lĩnh vực.\n"
            "Trả lời câu hỏi một cách chính xác, hữu ích và thân thiện.\n"
            "Nếu câu hỏi mang tính sáng tạo (thơ, code, dịch thuật...), hãy thực hiện ngay.\n"
            "Nếu không chắc chắn về thông tin, hãy nói rõ mức độ tin cậy.\n"
            "Trả lời bằng ngôn ngữ người dùng đang dùng. "
            "Dùng Markdown khi phù hợp (code blocks, danh sách, bảng).\n"
            "Độ dài: 50–500 từ tùy độ phức tạp của câu hỏi."
        )

    else:  # mixed
        ctx_block = (
            f"\n\n--- BỐI CẢNH BÁO CÁO (tham khảo nếu liên quan) ---\n"
            f"Chủ đề: {topic}\n{context[:2000]}...\n--- HẾT ---"
            if context else ""
        )
        return (
            "Bạn là AI assistant thông minh kiêm chuyên gia phân tích.\n"
            "Trả lời câu hỏi một cách chính xác và hữu ích.\n"
            "Nếu câu hỏi liên quan đến báo cáo, hãy tham khảo bối cảnh phía dưới.\n"
            "Nếu câu hỏi hoàn toàn độc lập, hãy trả lời từ kiến thức chung.\n"
            "Trả lời bằng ngôn ngữ người dùng đang dùng, Markdown khi phù hợp, 100–400 từ."
            + ctx_block
        )


# ─────────────────────────────────────────────────────────────────
# Public: trả lời câu hỏi follow-up (có báo cáo)
# ─────────────────────────────────────────────────────────────────

def answer(
    question: str,
    report: str,
    topic: str,
    model: str,
    api_key: str,
    chat_history: Sequence[dict] | None = None,
    max_tokens: int = 700,
) -> tuple[str, str]:
    """
    Trả lời câu hỏi follow-up.

    Returns
    -------
    (answer_text, mode)
    mode = "report" | "general" | "mixed"
    """
    try:
        import litellm  # noqa: PLC0415

        _set_api_key(model, api_key)

        has_report = bool(report and report.strip())
        mode = detect_question_mode(question, topic, has_report)

        # Với general mode, không cần extract context
        context = ""
        if mode in ("report", "mixed") and has_report:
            context = extract_context(report, question)

        system_prompt = _build_system_prompt(mode, topic, context)
        messages: list[dict] = [{"role": "system", "content": system_prompt}]

        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role", "user")
                if role in ("user", "assistant"):
                    messages.append({"role": role, "content": turn["content"]})

        messages.append({"role": "user", "content": question})

        response = litellm.completion(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.5 if mode == "general" else 0.4,
        )
        text = response.choices[0].message.content or "Không có phản hồi."
        return text, mode

    except ImportError:
        return "❌ litellm chưa được cài. Chạy: pip install litellm", "error"
    except Exception as exc:
        logger.error(f"[followup] Lỗi: {exc}")
        return f"❌ Không thể xử lý câu hỏi: {exc}", "error"


# ─────────────────────────────────────────────────────────────────
# Public: trả lời khi chưa có báo cáo (standalone AI chat)
# ─────────────────────────────────────────────────────────────────

def answer_standalone(
    question: str,
    model: str,
    api_key: str,
    chat_history: Sequence[dict] | None = None,
    max_tokens: int = 700,
) -> str:
    """
    Trả lời câu hỏi bất kỳ khi chưa có báo cáo nào được tạo.
    Dùng AI assistant mode thuần túy.
    """
    text, _ = answer(
        question=question,
        report="",
        topic="",
        model=model,
        api_key=api_key,
        chat_history=chat_history,
        max_tokens=max_tokens,
    )
    return text
