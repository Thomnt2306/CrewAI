"""
mcp_tool_manager.py — MCP Auto Tool Decision Engine  (v1.0)
════════════════════════════════════════════════════════════════════
Tính năng:
  ✦ Phân tích topic bằng LLM để quyết định tool nào cần thiết.
  ✦ Tự động pip install package nếu chưa có.
  ✦ Registry định nghĩa tất cả tool có sẵn + metadata.
  ✦ Fallback graceful: nếu install thất bại, bỏ qua tool đó.
  ✦ Stream tiến trình ra queue để UI hiển thị theo thời gian thực.
  ✦ Cache kết quả quyết định theo (topic_hash, provider).
════════════════════════════════════════════════════════════════════
Cách dùng:
    from mcp_tool_manager import MCPToolManager

    mgr = MCPToolManager(stream_queue=q, llm=llm)
    tools = mgr.resolve_tools(topic, serper_key=serper_key)
    # → trả về list[BaseTool] sẵn dùng cho CrewAI agents
════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import queue as q_mod
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Tool Registry  —  thêm tool mới ở đây
# ─────────────────────────────────────────────────────────────────

@dataclass
class ToolSpec:
    """Đặc tả một tool trong registry."""
    id:          str            # key định danh duy nhất
    name:        str            # tên hiển thị
    description: str            # mô tả ngắn gọn cho LLM phán đoán
    package:     str            # pip package cần cài (vd: "crewai-tools")
    import_path: str            # dotted path để import class
    class_name:  str            # tên class cuối
    init_kwargs: dict = field(default_factory=dict)  # kwargs cố định khi khởi tạo
    env_key:     str | None = None    # biến môi trường cần (None = không cần)
    env_value:   str | None = None    # value để set env_key (None = lấy từ os.environ)
    tags:        list[str] = field(default_factory=list)
    # Tags quyết định khi nào tool được chọn (ưu tiên match tag)
    # Ví dụ: ["search", "web"] → chọn khi topic liên quan tìm kiếm web


TOOL_REGISTRY: list[ToolSpec] = [
    # ── Web Search ───────────────────────────────────────────────
    ToolSpec(
        id          = "serper_search",
        name        = "SerperDev Web Search",
        description = "Tìm kiếm thông tin trên web qua Serper API. Nhanh, chính xác, có thể lọc theo ngày.",
        package     = "crewai-tools",
        import_path = "crewai_tools",
        class_name  = "SerperDevTool",
        env_key     = "SERPER_API_KEY",
        tags        = ["search", "web", "news", "realtime", "research"],
    ),
    ToolSpec(
        id          = "duckduckgo_search",
        name        = "DuckDuckGo Search",
        description = "Tìm kiếm web miễn phí qua DuckDuckGo. Không cần API key.",
        package     = "duckduckgo-search",
        import_path = "langchain_community.tools",
        class_name  = "DuckDuckGoSearchRun",
        tags        = ["search", "web", "free", "research"],
    ),
    ToolSpec(
        id          = "website_search",
        name        = "Website Search Tool",
        description = "Tìm kiếm ngữ nghĩa trong nội dung một website cụ thể.",
        package     = "crewai-tools",
        import_path = "crewai_tools",
        class_name  = "WebsiteSearchTool",
        tags        = ["search", "web", "semantic", "research"],
    ),
    # ── Finance ──────────────────────────────────────────────────
    ToolSpec(
        id          = "yfinance",
        name        = "Yahoo Finance",
        description = "Lấy giá cổ phiếu, tỷ giá, dữ liệu tài chính từ Yahoo Finance.",
        package     = "yfinance",
        import_path = "__custom__",   # dùng custom instantiator
        class_name  = "YFinanceTool",
        tags        = ["finance", "stock", "market", "investment", "trading", "gold", "vàng"],
    ),
    # ── Wikipedia ────────────────────────────────────────────────
    ToolSpec(
        id          = "wikipedia",
        name        = "Wikipedia Search",
        description = "Tra cứu thông tin nền từ Wikipedia. Phù hợp topic học thuật, lịch sử, khoa học.",
        package     = "wikipedia",
        import_path = "__custom__",   # dùng custom instantiator
        class_name  = "WikipediaTool",
        tags        = ["research", "academic", "history", "science", "background"],
    ),
    # ── File & Code ──────────────────────────────────────────────
    ToolSpec(
        id          = "file_read",
        name        = "File Read Tool",
        description = "Đọc nội dung file từ hệ thống — hữu ích khi cần phân tích tài liệu.",
        package     = "crewai-tools",
        import_path = "crewai_tools",
        class_name  = "FileReadTool",
        tags        = ["file", "document", "local"],
    ),
    # ── Web Scraping ─────────────────────────────────────────────
    ToolSpec(
        id          = "scrape_website",
        name        = "Website Scraper",
        description = "Lấy nội dung đầy đủ của một trang web cụ thể (URL).",
        package     = "crewai-tools",
        import_path = "crewai_tools",
        class_name  = "ScrapeWebsiteTool",
        tags        = ["scrape", "web", "content", "url", "research"],
    ),
    # ── Semantic Search ──────────────────────────────────────────
    ToolSpec(
        id          = "exa_search",
        name        = "Exa Neural Search",
        description = "Tìm kiếm ngữ nghĩa chuyên sâu cho nghiên cứu kỹ thuật/khoa học.",
        package     = "exa-py",
        import_path = "crewai_tools",
        class_name  = "EXASearchTool",
        env_key     = "EXA_API_KEY",
        tags        = ["search", "semantic", "technical", "science", "research"],
    ),
]

# index nhanh
_REGISTRY_BY_ID: dict[str, ToolSpec] = {t.id: t for t in TOOL_REGISTRY}


# ─────────────────────────────────────────────────────────────────
# Decision Engine  —  quyết định tool nào phù hợp với topic
# ─────────────────────────────────────────────────────────────────

_DECISION_PROMPT = """\
Bạn là một kỹ sư AI chuyên thiết kế pipeline nghiên cứu tự động.
Nhiệm vụ: Phân tích chủ đề nghiên cứu và chọn các tool phù hợp nhất.

## Chủ đề nghiên cứu:
{topic}

## Danh sách tool có sẵn (CHỈ dùng đúng id trong cột "id"):
{tool_list}

## Quy tắc lựa chọn:
1. Luôn chọn ít nhất một search tool (serper_search > duckduckgo_search theo thứ tự ưu tiên).
2. Chọn thêm tối đa 2 tool chuyên biệt phù hợp với topic.
3. Chỉ chọn tool có env_required=true nếu key đó có sẵn (đã được đánh dấu available=yes).
4. Không chọn nhiều hơn 4 tool tổng cộng.
5. QUAN TRỌNG: Giá trị trong "selected_tools" phải là ID chính xác từ cột "id" ở trên,
   ví dụ: "serper_search", "duckduckgo_search", "yfinance", "wikipedia", v.v.
   KHÔNG dùng tên hiển thị như "Serper Search" hay "Yahoo Finance".

## Output — JSON thuần, không markdown, không giải thích thêm:
{{
  "selected_tools": ["id1", "id2"],
  "reasoning": "Giải thích ngắn gọn",
  "confidence": 0.85
}}
"""

# Cache: (topic_hash, env_signature) → list[str]
_decision_cache: dict[str, list[str]] = {}


def _topic_hash(topic: str, env_sig: str) -> str:
    return hashlib.md5(f"{topic}|{env_sig}".encode()).hexdigest()[:12]


def _env_signature(serper_key: str | None, exa_key: str | None) -> str:
    """Tóm tắt trạng thái env key để dùng trong cache key."""
    parts = []
    if serper_key: parts.append("serper")
    if exa_key:    parts.append("exa")
    return ",".join(parts) or "nokeys"


def _tool_list_for_prompt(serper_key: str | None, exa_key: str | None) -> str:
    lines = []
    for t in TOOL_REGISTRY:
        env_status = ""
        if t.env_key == "SERPER_API_KEY":
            env_status = " [env_required=true, available={}]".format(
                "yes" if (serper_key or os.getenv("SERPER_API_KEY")) else "no"
            )
        elif t.env_key == "EXA_API_KEY":
            env_status = " [env_required=true, available={}]".format(
                "yes" if (exa_key or os.getenv("EXA_API_KEY")) else "no"
            )
        lines.append(
            f'id="{t.id}" | name="{t.name}" | {t.description}'
            f" | tags={t.tags}{env_status}"
        )
    return "\n".join(lines)


# Bảng map tên hiển thị / alias → ID chính xác
_NAME_TO_ID: dict[str, str] = {
    # serper
    "serper_search": "serper_search",
    "serper":        "serper_search",
    "serperdev":     "serper_search",
    "serper search": "serper_search",
    "serperdev web search": "serper_search",
    # duckduckgo
    "duckduckgo_search":    "duckduckgo_search",
    "duckduckgo":           "duckduckgo_search",
    "duckduckgo search":    "duckduckgo_search",
    # wikipedia
    "wikipedia":            "wikipedia",
    "wikipedia search":     "wikipedia",
    # code interpreter
    "code_interpreter":     "code_interpreter",
    "code interpreter":     "code_interpreter",
    "codeinterpreter":      "code_interpreter",
    # file read
    "file_read":            "file_read",
    "file read":            "file_read",
    "filereadtool":         "file_read",
    # yfinance
    "yfinance":             "yfinance",
    "yahoo finance":        "yfinance",
    "yahoofinance":         "yfinance",
    "yahoo_finance":        "yfinance",
    "yahoo finance news":   "yfinance",
    "yahoo finance tool":   "yfinance",
    "tài chính":            "yfinance",
    "chứng khoán":          "yfinance",
    "cổ phiếu":             "yfinance",
    "vàng":                 "yfinance",
    # website search
    "website_search":       "website_search",
    "website search":       "website_search",
    "websitesearchtool":    "website_search",
    # scrape
    "scrape_website":       "scrape_website",
    "scrape website":       "scrape_website",
    "website scraper":      "scrape_website",
    "websitescraper":       "scrape_website",
    # exa
    "exa_search":           "exa_search",
    "exa search":           "exa_search",
    "exa neural search":    "exa_search",
    "exa":                  "exa_search",
}


def _resolve_tool_id(raw: str) -> str | None:
    """
    Chuyển bất kỳ string nào LLM trả về thành ID hợp lệ.
    Thử theo thứ tự: exact match → lowercase normalize → alias map → partial match.
    """
    s = raw.strip()
    # 1. Exact match trong registry
    if s in _REGISTRY_BY_ID:
        return s
    # 2. Lowercase + underscore normalize
    normalized = s.lower().replace("-", "_").replace(" ", "_")
    if normalized in _REGISTRY_BY_ID:
        return normalized
    # 3. Alias map (lowercase)
    alias = _NAME_TO_ID.get(s.lower())
    if alias:
        return alias
    alias = _NAME_TO_ID.get(normalized.replace("_", " "))
    if alias:
        return alias
    # 4. Partial match: xem có ID nào chứa trong string không
    s_lower = s.lower()
    for tid in _REGISTRY_BY_ID:
        if tid in s_lower or s_lower in tid:
            return tid
    return None


def decide_tools_with_llm(
    topic: str,
    llm: Any,
    serper_key: str | None = None,
    exa_key: str | None = None,
    stream_queue: q_mod.Queue | None = None,
) -> list[str]:
    """
    Dùng LLM để quyết định tool IDs phù hợp với topic.
    Trả về list[str] chứa tool IDs.
    """
    def _push(msg: str):
        if stream_queue:
            try:
                stream_queue.put_nowait(("mcp_info", msg))
            except q_mod.Full:
                pass

    env_sig  = _env_signature(serper_key, exa_key)
    cache_k  = _topic_hash(topic, env_sig)
    if cache_k in _decision_cache:
        cached = _decision_cache[cache_k]
        _push(f"🗂️  Tool decision cached: {cached}")
        return cached

    prompt = _DECISION_PROMPT.format(
        topic=topic,
        tool_list=_tool_list_for_prompt(serper_key, exa_key),
    )

    _push("🤖 Đang phân tích topic để chọn tool phù hợp...")

    try:
        # Gọi LLM qua crewai LLM interface
        response_text: str = llm.call(messages=[{"role": "user", "content": prompt}])

        # Parse JSON từ response
        raw = response_text.strip()
        # Strip markdown fences nếu có
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
        if raw.endswith("```"):
            raw = "\n".join(raw.split("\n")[:-1])
        raw = raw.strip()

        data = json.loads(raw)
        selected = data.get("selected_tools", [])
        reasoning = data.get("reasoning", "")
        confidence = data.get("confidence", 0.0)

        # Resolve: chấp nhận mọi format LLM trả về → ID hợp lệ
        valid: list[str] = []
        for raw_id in selected:
            resolved = _resolve_tool_id(str(raw_id))
            if resolved and resolved not in valid:
                valid.append(resolved)
            elif not resolved:
                _push(f"⚠️  Không nhận dạng được tool: '{raw_id}' — bỏ qua")

        # Safety net: đảm bảo luôn có search tool
        has_search = any(tid in valid for tid in ("serper_search", "duckduckgo_search"))
        if not has_search:
            default = "serper_search" if (serper_key or os.getenv("SERPER_API_KEY")) else "duckduckgo_search"
            valid.insert(0, default)
            _push(f"🔧 Tự thêm search tool mặc định: {default}")

        _push(f"✅ Đã chọn {len(valid)} tool(s): {valid}")
        _push(f"📝 Lý do: {reasoning[:200]}")
        if confidence < 0.6:
            _push(f"⚠️  Confidence thấp ({confidence:.0%}) — kiểm tra lại tool selection")

        _decision_cache[cache_k] = valid
        return valid

    except json.JSONDecodeError as e:
        _push(f"⚠️  LLM trả JSON không hợp lệ: {e} — dùng default tools")
        logger.warning(f"[MCP] JSON parse error: {e}")
        return _fallback_tool_ids(serper_key)
    except Exception as e:
        _push(f"⚠️  Lỗi LLM decision: {e} — dùng default tools")
        logger.warning(f"[MCP] LLM decision error: {e}")
        return _fallback_tool_ids(serper_key)


def decide_tools_heuristic(
    topic: str,
    serper_key: str | None = None,
    stream_queue: q_mod.Queue | None = None,
) -> list[str]:
    """
    Fallback heuristic (không cần LLM): match keyword trong topic với tags.
    Nhanh và không tốn token.
    """
    def _push(msg: str):
        if stream_queue:
            try:
                stream_queue.put_nowait(("mcp_info", msg))
            except q_mod.Full:
                pass

    topic_lower = topic.lower()
    scores: dict[str, int] = {}

    for spec in TOOL_REGISTRY:
        # Bỏ qua tool cần key mà không có
        if spec.env_key == "SERPER_API_KEY" and not (
            serper_key or os.getenv("SERPER_API_KEY")
        ):
            continue
        if spec.env_key and spec.env_key not in ("SERPER_API_KEY",):
            if not os.getenv(spec.env_key):
                continue

        score = 0
        for tag in spec.tags:
            if tag in topic_lower:
                score += 3
        # Keyword matching thô
        keyword_map = {
            "serper_search": ["tìm kiếm", "search", "web", "tin tức", "news", "thị trường", "market"],
            "duckduckgo_search": ["tìm kiếm", "search", "web", "thông tin"],
            "wikipedia": ["lịch sử", "history", "khái niệm", "định nghĩa", "wikipedia", "khoa học", "science"],
            "code_interpreter": ["code", "lập trình", "tính toán", "biểu đồ", "chart", "data", "dữ liệu", "python"],
            "yfinance": ["cổ phiếu", "stock", "tài chính", "finance", "đầu tư", "investment", "chứng khoán"],
            "scrape_website": ["website", "trang web", "url", "scrape", "nội dung web"],
            "exa_search": ["semantic", "ngữ nghĩa", "học thuật", "academic", "paper", "research"],
        }
        for kw in keyword_map.get(spec.id, []):
            if kw in topic_lower:
                score += 2
        scores[spec.id] = score

    # Sắp xếp và lấy top tools
    ranked = sorted(scores, key=lambda k: scores[k], reverse=True)

    # Đảm bảo luôn có search tool
    result: list[str] = []
    for sid in ranked:
        if scores[sid] > 0 and len(result) < 3:
            result.append(sid)

    if not any(sid in result for sid in ("serper_search", "duckduckgo_search")):
        # Thêm search tool mặc định
        result.insert(0, "serper_search" if (serper_key or os.getenv("SERPER_API_KEY")) else "duckduckgo_search")

    result = result[:3]  # tối đa 3 tool
    _push(f"🔍 Heuristic chọn: {result}")
    return result


def _fallback_tool_ids(serper_key: str | None) -> list[str]:
    """Default tools khi mọi thứ thất bại."""
    if serper_key or os.getenv("SERPER_API_KEY"):
        return ["serper_search"]
    return ["duckduckgo_search"]


# ─────────────────────────────────────────────────────────────────
# Package Installer  —  tự động pip install khi cần
# ─────────────────────────────────────────────────────────────────

_installed_cache: set[str] = set()


def ensure_package(
    package: str,
    stream_queue: q_mod.Queue | None = None,
) -> bool:
    """
    Kiểm tra và cài package nếu chưa có.
    Trả về True nếu sẵn sàng, False nếu thất bại.
    """
    def _push(msg: str):
        if stream_queue:
            try:
                stream_queue.put_nowait(("mcp_install", msg))
            except q_mod.Full:
                pass

    if package in _installed_cache:
        return True

    # Thử import trực tiếp (dùng package name → module name mapping)
    module_name = package.replace("-", "_").split("[")[0]
    try:
        importlib.import_module(module_name)
        _installed_cache.add(package)
        return True
    except ImportError:
        pass

    # Cần cài
    _push(f"📦 Đang cài: {package}...")
    logger.info(f"[MCP] pip install {package}")

    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", package],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            _installed_cache.add(package)
            # Invalidate importlib cache
            importlib.invalidate_caches()
            _push(f"✅ Đã cài: {package}")
            return True
        else:
            _push(f"❌ Cài thất bại: {package} | {result.stderr[:200]}")
            logger.error(f"[MCP] pip install {package} failed: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        _push(f"⏱️  Timeout khi cài: {package}")
        return False
    except Exception as e:
        _push(f"❌ Lỗi khi cài {package}: {e}")
        return False


# ─────────────────────────────────────────────────────────────────
# Tool Instantiator  —  tạo instance từ ToolSpec
# ─────────────────────────────────────────────────────────────────

def _make_ddg_tool():
    """
    DuckDuckGoSearchRun không phải crewai BaseTool nên phải wrap.
    """
    from langchain_community.tools import DuckDuckGoSearchRun
    from crewai.tools import BaseTool

    _ddg = DuckDuckGoSearchRun()

    class _DDGTool(BaseTool):
        name: str = "web_search_duckduckgo"
        description: str = (
            "Tìm kiếm thông tin trên web qua DuckDuckGo. "
            "Input: câu truy vấn. Dùng tiếng Anh + năm hiện tại."
        )
        def _run(self, query: str) -> str:
            try:
                return _ddg.run(query)
            except Exception as exc:
                return f"Lỗi tìm kiếm: {exc}"

    return _DDGTool()


def _make_yfinance_tool():
    """Yahoo Finance tool — dùng thư viện yfinance trực tiếp."""
    import yfinance as yf
    from crewai.tools import BaseTool

    class _YFinanceTool(BaseTool):
        name: str = "yahoo_finance"
        description: str = (
            "Lấy giá và thông tin tài chính từ Yahoo Finance. "
            "Input: mã ticker hoặc từ khóa (ví dụ: 'AAPL', 'GC=F' cho vàng, 'BTC-USD' cho Bitcoin, 'VN-INDEX'). "
            "Trả về giá hiện tại, thay đổi trong ngày, và tóm tắt tin tức."
        )
        def _run(self, query: str) -> str:
            try:
                # Map từ khóa tiếng Việt thường gặp → mã ticker
                _vn_map = {
                    "vàng": "GC=F", "gold": "GC=F",
                    "bitcoin": "BTC-USD", "btc": "BTC-USD",
                    "dầu": "CL=F", "oil": "CL=F",
                    "đô la": "DX-Y.NYB", "usd": "DX-Y.NYB",
                }
                ticker_sym = _vn_map.get(query.strip().lower(), query.strip().upper())
                ticker = yf.Ticker(ticker_sym)

                # fast_info ít bị lỗi hơn .info
                try:
                    fi = ticker.fast_info
                    price    = getattr(fi, "last_price",    None)
                    prev     = getattr(fi, "previous_close", None)
                    currency = getattr(fi, "currency",       "")
                    change_pct = ((price - prev) / prev * 100) if price and prev else None
                    result = (
                        f"Ticker: {ticker_sym}\n"
                        f"Giá hiện tại: {price} {currency}\n"
                    )
                    if change_pct is not None:
                        result += f"Thay đổi: {change_pct:+.2f}%\n"
                except Exception:
                    result = f"Ticker: {ticker_sym}\n(Không lấy được giá real-time)\n"

                # Thêm tin tức
                try:
                    news = ticker.news[:3]
                    if news:
                        result += "\nTin tức gần đây:\n"
                        for n in news:
                            result += f"- {n.get('title', '')}\n"
                except Exception:
                    pass
                return result
            except Exception as exc:
                return f"Lỗi Yahoo Finance ({query}): {exc}"

    return _YFinanceTool()


def _make_wikipedia_tool():
    """Wikipedia tool — dùng thư viện wikipedia trực tiếp."""
    import wikipedia as _wiki
    from crewai.tools import BaseTool

    _wiki.set_lang("vi")  # ưu tiên tiếng Việt, tự fallback sang English

    class _WikipediaTool(BaseTool):
        name: str = "wikipedia_search"
        description: str = (
            "Tra cứu thông tin nền từ Wikipedia. "
            "Input: từ khóa cần tra cứu. "
            "Phù hợp cho lịch sử, khái niệm học thuật, tiểu sử, khoa học."
        )
        def _run(self, query: str) -> str:
            try:
                # Thử tiếng Việt trước
                try:
                    _wiki.set_lang("vi")
                    summary = _wiki.summary(query, sentences=5, auto_suggest=True)
                    return f"[Wikipedia VI] {summary}"
                except Exception:
                    pass
                # Fallback sang tiếng Anh
                _wiki.set_lang("en")
                summary = _wiki.summary(query, sentences=5, auto_suggest=True)
                return f"[Wikipedia EN] {summary}"
            except Exception as exc:
                return f"Lỗi Wikipedia ({query}): {exc}"

    return _WikipediaTool()


def instantiate_tool(
    spec: ToolSpec,
    serper_key: str | None = None,
    exa_key: str | None = None,
    stream_queue: q_mod.Queue | None = None,
) -> Any | None:
    """
    Khởi tạo tool từ ToolSpec. Trả về instance hoặc None nếu thất bại.
    """
    def _push(msg: str):
        if stream_queue:
            try:
                stream_queue.put_nowait(("mcp_info", msg))
            except q_mod.Full:
                pass

    # Đặt env var nếu cần
    if spec.env_key:
        val = None
        if spec.env_key == "SERPER_API_KEY":
            val = serper_key or os.getenv("SERPER_API_KEY")
        elif spec.env_key == "EXA_API_KEY":
            val = exa_key or os.getenv("EXA_API_KEY")
        else:
            val = spec.env_value or os.getenv(spec.env_key)

        if not val:
            _push(f"⚠️  Bỏ qua {spec.name}: thiếu {spec.env_key}")
            return None
        os.environ[spec.env_key] = val

    # DuckDuckGo cần xử lý đặc biệt
    if spec.id == "duckduckgo_search":
        if not ensure_package("langchain-community", stream_queue):
            return None
        if not ensure_package("duckduckgo-search", stream_queue):
            return None
        try:
            tool = _make_ddg_tool()
            _push(f"🔧 Khởi tạo: {spec.name} ✓")
            return tool
        except Exception as e:
            _push(f"❌ Lỗi khởi tạo {spec.name}: {e}")
            return None

    # Custom tools (import_path == "__custom__") — factory thủ công
    if spec.import_path == "__custom__":
        if not ensure_package(spec.package, stream_queue):
            return None
        try:
            factory_map = {
                "YFinanceTool":  _make_yfinance_tool,
                "WikipediaTool": _make_wikipedia_tool,
            }
            factory = factory_map.get(spec.class_name)
            if not factory:
                _push(f"❌ Không có factory cho: {spec.class_name}")
                return None
            tool = factory()
            _push(f"🔧 Khởi tạo: {spec.name} ✓")
            return tool
        except Exception as e:
            _push(f"❌ Lỗi khởi tạo {spec.name}: {e}")
            return None

    # Các tool khác — cài package rồi import class
    if not ensure_package(spec.package, stream_queue):
        return None

    try:
        module = importlib.import_module(spec.import_path)
        cls    = getattr(module, spec.class_name)
        kwargs = dict(spec.init_kwargs)
        tool   = cls(**kwargs)
        _push(f"🔧 Khởi tạo: {spec.name} ✓")
        return tool
    except Exception as e:
        _push(f"❌ Lỗi khởi tạo {spec.name}: {e}")
        logger.warning(f"[MCP] instantiate {spec.class_name} error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────
# MCPToolManager  —  entry point chính
# ─────────────────────────────────────────────────────────────────

class MCPToolManager:
    """
    Tự động quyết định, cài đặt, và trả về list tools cho CrewAI agents.

    Luồng:
      1. decide_tools()  — dùng LLM hoặc heuristic để chọn tool IDs
      2. install_tools() — pip install các package chưa có
      3. load_tools()    — tạo instance, inject env vars

    Stream events gửi ra queue:
      ("mcp_info", str)    — thông tin chung
      ("mcp_install", str) — tiến trình cài đặt
      ("mcp_ready", str)   — danh sách tool đã sẵn sàng
    """

    def __init__(
        self,
        stream_queue: q_mod.Queue | None = None,
        llm: Any | None = None,
        use_llm_decision: bool = True,
    ):
        self.stream_queue     = stream_queue
        self.llm              = llm
        self.use_llm_decision = use_llm_decision and (llm is not None)
        self._last_tool_ids:  list[str] = []
        self._last_tools:     list[Any] = []

    def _push(self, event: str, msg: str):
        if self.stream_queue:
            try:
                self.stream_queue.put_nowait((event, msg))
            except q_mod.Full:
                pass

    def resolve_tools(
        self,
        topic: str,
        serper_key: str | None = None,
        exa_key: str | None = None,
        force_ids: list[str] | None = None,
    ) -> list[Any]:
        """
        Pipeline đầy đủ: quyết định → cài đặt → khởi tạo → trả về tools.

        Args:
            topic:      Chủ đề nghiên cứu.
            serper_key: Serper API key (nếu có).
            exa_key:    Exa API key (nếu có).
            force_ids:  Nếu cung cấp, bỏ qua bước quyết định và dùng list này.

        Returns:
            list[BaseTool] sẵn dùng cho CrewAI.
        """
        start = time.time()
        self._push("mcp_info", f"🚀 MCPToolManager khởi động cho topic: '{topic[:80]}'")

        # ── Bước 1: Quyết định tool IDs ───────────────────────
        if force_ids:
            tool_ids = [tid for tid in force_ids if tid in _REGISTRY_BY_ID]
            self._push("mcp_info", f"📌 Force tool IDs: {tool_ids}")
        elif self.use_llm_decision:
            tool_ids = decide_tools_with_llm(
                topic, self.llm,
                serper_key=serper_key,
                exa_key=exa_key,
                stream_queue=self.stream_queue,
            )
        else:
            tool_ids = decide_tools_heuristic(
                topic,
                serper_key=serper_key,
                stream_queue=self.stream_queue,
            )

        self._last_tool_ids = tool_ids

        # ── Bước 2 & 3: Cài đặt + Khởi tạo ──────────────────
        tools: list[Any] = []
        for tid in tool_ids:
            spec = _REGISTRY_BY_ID.get(tid)
            if not spec:
                self._push("mcp_info", f"⚠️  Không tìm thấy spec cho tool ID: {tid}")
                continue

            # Cài package
            if not ensure_package(spec.package, self.stream_queue):
                # Nếu cài thất bại, cố gắng dùng tool tiếp theo cùng category
                alt = self._find_alternative(spec, tool_ids)
                if alt:
                    self._push("mcp_info", f"🔄 Thay bằng alternative: {alt}")
                    spec = _REGISTRY_BY_ID[alt]
                    if not ensure_package(spec.package, self.stream_queue):
                        continue
                else:
                    continue

            # Khởi tạo
            tool = instantiate_tool(
                spec,
                serper_key=serper_key,
                exa_key=exa_key,
                stream_queue=self.stream_queue,
            )
            if tool:
                tools.append(tool)

        # ── Đảm bảo luôn có ít nhất 1 search tool ────────────
        if not tools:
            self._push("mcp_info", "⚠️  Không có tool nào khởi tạo được — fallback DuckDuckGo")
            tools = self._emergency_fallback()

        self._last_tools = tools
        elapsed = time.time() - start
        names   = [getattr(t, "name", type(t).__name__) for t in tools]
        self._push("mcp_ready", f"{'|'.join(names)}")
        self._push("mcp_info", f"⚡ MCPToolManager hoàn tất trong {elapsed:.1f}s — {len(tools)} tool(s) sẵn sàng")

        return tools

    def _find_alternative(self, failed_spec: ToolSpec, used_ids: list[str]) -> str | None:
        """Tìm tool thay thế cùng tag, chưa được dùng."""
        for tag in failed_spec.tags:
            for spec in TOOL_REGISTRY:
                if spec.id not in used_ids and tag in spec.tags:
                    return spec.id
        return None

    def _emergency_fallback(self) -> list[Any]:
        """Khởi tạo DuckDuckGo không điều kiện."""
        try:
            ensure_package("duckduckgo-search")
            ensure_package("langchain-community")
            tool = _make_ddg_tool()
            self._push("mcp_ready", getattr(tool, "name", "web_search_duckduckgo"))
            return [tool]
        except Exception:
            return []

    @property
    def tool_names(self) -> list[str]:
        return [getattr(t, "name", type(t).__name__) for t in self._last_tools]

    @property
    def selected_ids(self) -> list[str]:
        return list(self._last_tool_ids)

    def get_registry_info(self) -> list[dict]:
        """Trả về thông tin registry để hiển thị UI."""
        return [
            {
                "id":          s.id,
                "name":        s.name,
                "description": s.description,
                "tags":        s.tags,
                "needs_key":   s.env_key is not None,
                "key_name":    s.env_key or "",
            }
            for s in TOOL_REGISTRY
        ]
