"""
app.py — Streamlit UI v4 cho CrewAI Research
═════════════════════════════════════════════════════════════════════
Nâng cấp v4 so với v3:
  ✦ Manager Agent  — toggle "Chế độ Manager Agent" ở sidebar.
                     Khi bật: Process.hierarchical + Manager card.
                     Khi tắt: Process.sequential như cũ (v3).
  ✦ Manager card   — hiển thị riêng trong sidebar, badge chế độ.
  ✦ Thông tin rõ   — sidebar luôn cho thấy đang dùng chế độ nào
                     và tại sao Manager tốn nhiều token hơn.
═════════════════════════════════════════════════════════════════════
Chạy: streamlit run app.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from crew          import CrewCancelledException, PROVIDER_MODELS
from crew_extended import ExtendedResearchCrew as ResearchCrew, preview_context
from followup import answer as followup_answer, answer_standalone, detect_question_mode
from history  import save_report, list_reports, load_report, delete_report, report_to_html

load_dotenv()

# ─────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CrewAI Research v4",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0d0f14; color: #e8eaf0; }

[data-testid="stSidebar"] {
    background: #13151c !important;
    border-right: 1px solid #1e2130;
}

.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg,#00d4ff 0%,#7b5ef8 50%,#ff6b6b 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: .2rem;
}
.hero-sub { color: #6b7280; font-size: .9rem; margin-bottom: 1.5rem; }

/* Agent cards — thêm màu cho manager */
.agent-card {
    background: #13151c; border: 1px solid #1e2130;
    border-radius: 12px; padding: .9rem 1.1rem;
    margin-bottom: .6rem; transition: border-color .3s;
}
.agent-card.active          { border-color: #00d4ff; box-shadow: 0 0 16px rgba(0,212,255,.12); }
.agent-card.done            { border-color: #22c55e; }
.agent-card.manager-active  { border-color: #f59e0b; box-shadow: 0 0 16px rgba(245,158,11,.18); }
.agent-card.manager-done    { border-color: #22c55e; }
.agent-name { font-family: 'Space Mono',monospace; font-size: .8rem; font-weight:700;
              color:#00d4ff; text-transform:uppercase; letter-spacing:.05em; }
.agent-name.manager-name { color: #f59e0b; }
.agent-role   { font-size:.85rem; color:#9ca3af; margin-top:.1rem; }
.agent-status { font-size:.75rem; margin-top:.35rem; color:#4b5563; }

.metric-row  { display:flex; gap:.8rem; margin-bottom:1.2rem; }
.metric-card { flex:1; background:#13151c; border:1px solid #1e2130;
               border-radius:10px; padding:.9rem; text-align:center; }
.metric-value { font-family:'Space Mono',monospace; font-size:1.5rem;
                font-weight:700; color:#00d4ff; }
.metric-label { font-size:.72rem; color:#6b7280; margin-top:.15rem;
                text-transform:uppercase; letter-spacing:.05em; }

.result-box { background:#13151c; border:1px solid #1e2130;
              border-radius:12px; padding:1.4rem; line-height:1.75; }

.log-box {
    background:#0a0c10; border:1px solid #1e2130; border-radius:8px;
    padding:1rem; font-family:'Space Mono',monospace; font-size:.72rem;
    color:#4ade80; max-height:320px; overflow-y:auto;
    white-space:pre-wrap; word-break:break-word;
}
.log-line-step    { color: #4ade80; }
.log-line-verbose { color: #94a3b8; font-size:.7rem; }
.log-line-warning   { color: #fbbf24; }
.log-line-ollama-err {
    color: #fca5a5; font-weight: 600;
    background: rgba(185,28,28,.13);
    border-left: 3px solid #dc2626;
    padding: 4px 8px; border-radius: 0 6px 6px 0;
    margin: 3px 0; display: block;
}
.log-line-info    { color: #60a5fa; }
.log-line-done    { color: #a78bfa; font-weight:600; }
.log-line-cancel  { color: #f87171; }
.log-line-manager    { color: #f59e0b; font-weight:600; }
.log-line-delegate   { 
    color: #e0d7ff; font-weight: 500;
    background: linear-gradient(90deg,rgba(109,40,217,.18) 0%,transparent 100%);
    border-left: 3px solid #7c3aed;
    padding: 4px 8px; border-radius: 0 6px 6px 0;
    margin: 3px 0; display:block;
}
.delegate-agent  { color: #a78bfa; font-weight: 700; }
.delegate-reason { color: #c4b5fd; font-size: .72rem; margin-top:2px; display:block; }
.delegate-ctx    { color: #8b5cf6; font-size: .69rem; font-style:italic; }

.error-box {
    background:#1a0a0a; border:1px solid #7f1d1d; border-radius:8px;
    padding:1rem; font-family:'Space Mono',monospace; font-size:.73rem;
    color:#fca5a5; max-height:400px; overflow-y:auto;
    white-space:pre-wrap; word-break:break-word;
}

.badge-search   { display:inline-block; background:#064e3b; color:#6ee7b7;
                  border:1px solid #065f46; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600; }
.badge-llm      { display:inline-block; background:#1e1b4b; color:#a5b4fc;
                  border:1px solid #312e81; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600; }
.badge-cancel   { display:inline-block; background:#450a0a; color:#fca5a5;
                  border:1px solid #7f1d1d; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600; }
.badge-manager  { display:inline-block; background:#451a03; color:#fcd34d;
                  border:1px solid #78350f; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600; }
.badge-seq      { display:inline-block; background:#0c1a2e; color:#7dd3fc;
                  border:1px solid #1e3a5f; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600; }
.badge-mcp      { display:inline-block; background:#0f1f2e; color:#38bdf8;
                  border:1px solid #0369a1; border-radius:20px;
                  padding:.2rem .7rem; font-size:.75rem; font-weight:600;
                  margin:.1rem .2rem; }
.log-line-mcp      { color: #38bdf8; font-size:.72rem; }
.log-line-mcp-install { color: #fbbf24; font-size:.7rem; font-style:italic; }
.mcp-panel {
    background: #0a1520; border: 1px solid #0f3460;
    border-radius: 10px; padding: .85rem 1rem; margin: .5rem 0;
}
.mcp-panel-title { font-family:'Space Mono',monospace; font-size:.76rem;
                   font-weight:700; color:#38bdf8; margin-bottom:.4rem; }
.mcp-tool-chip {
    display:inline-block; background:#0d2137; color:#7dd3fc;
    border:1px solid #1e4a6e; border-radius:6px;
    padding:.15rem .5rem; font-size:.7rem; margin:.1rem .2rem;
}

/* Manager mode toggle box */
.manager-box {
    background: linear-gradient(135deg, #1a1200 0%, #1a0d00 100%);
    border: 1px solid #78350f; border-radius: 10px;
    padding: .8rem 1rem; margin: .5rem 0 .8rem;
}
.manager-box-title { font-family:'Space Mono',monospace; font-size:.78rem;
                     font-weight:700; color:#f59e0b; margin-bottom:.3rem; }
.manager-box-desc  { font-size:.73rem; color:#92400e; line-height:1.5; }

.chat-msg-user { background:#1e2130; border-radius:10px 10px 3px 10px;
                 padding:.7rem 1rem; margin:.5rem 0; font-size:.9rem; }
.chat-msg-ai   { background:#0f1820; border:1px solid #1e3a5f;
                 border-radius:10px 10px 10px 3px;
                 padding:.7rem 1rem; margin:.5rem 0;
                 font-size:.9rem; line-height:1.65; }
.chat-label-user { font-size:.7rem; color:#6b7280; margin-bottom:.25rem; text-align:right; }
.chat-label-ai   { font-size:.7rem; color:#3b82f6; margin-bottom:.25rem; }

.hist-item { background:#13151c; border:1px solid #1e2130; border-radius:8px;
             padding:.65rem .9rem; margin-bottom:.4rem; }
.hist-topic { font-size:.82rem; font-weight:600; color:#e8eaf0; }
.hist-meta  { font-size:.7rem; color:#4b5563; margin-top:.15rem; }

/* ── Activity Feed ── */
.activity-feed {
    background: #080a0f;
    border: 1px solid #1e2130;
    border-radius: 12px;
    padding: 0;
    overflow: hidden;
}
.activity-feed-header {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: .65rem 1rem;
    background: #0d0f14;
    border-bottom: 1px solid #1e2130;
    font-family: 'Space Mono', monospace;
    font-size: .72rem;
    color: #4b5563;
    letter-spacing: .06em;
    text-transform: uppercase;
}
.activity-feed-header .dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #00d4ff;
    box-shadow: 0 0 6px #00d4ff88;
    animation: pulse-dot 1.4s ease-in-out infinite;
}
@keyframes pulse-dot { 0%,100%{opacity:1} 50%{opacity:.35} }
.activity-feed-body {
    padding: .6rem .85rem;
    max-height: 420px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 2px;
}
/* ── Event rows ── */
.ev { display:flex; align-items:flex-start; gap:8px; padding:3px 0; }
.ev-time {
    font-family:'Space Mono',monospace; font-size:.64rem;
    color:#374151; min-width:42px; padding-top:1px; flex-shrink:0;
}
.ev-icon { font-size:.9rem; flex-shrink:0; line-height:1.4; }
.ev-body { font-size:.76rem; line-height:1.55; flex:1; min-width:0; word-break:break-word; }

/* colour variants */
.ev-agent-start .ev-body  { color:#60a5fa; }
.ev-agent-done  .ev-body  { color:#a78bfa; font-weight:600; }
.ev-manager     .ev-body  { color:#f59e0b; font-weight:600; }
.ev-delegate    { background: linear-gradient(90deg,rgba(109,40,217,.13) 0%,transparent 100%);
                  border-left:2px solid #7c3aed; border-radius:0 6px 6px 0;
                  padding:4px 8px; margin:2px 0; }
.ev-delegate    .ev-body  { color:#c4b5fd; }
.ev-delegate    .ev-sub   { font-size:.68rem; color:#8b5cf6; font-style:italic; margin-top:2px; }
.ev-tool        .ev-body  { color:#34d399; }
.ev-tool-result .ev-body  { color:#6ee7b7; font-size:.7rem; }
.ev-thought     .ev-body  { color:#9ca3af; font-size:.72rem; font-style:italic; }
.ev-warning     .ev-body  { color:#fbbf24; }
.ev-error       { background:rgba(185,28,28,.1); border-left:2px solid #dc2626;
                  border-radius:0 4px 4px 0; padding:4px 8px; margin:2px 0; }
.ev-error       .ev-body  { color:#fca5a5; font-weight:600; }
.ev-model       .ev-body  { color:#38bdf8; }
.ev-mcp         .ev-body  { color:#38bdf8; }
.ev-mcp-ready   .ev-body  { color:#34d399; }
.ev-step        .ev-body  { color:#d1d5db; }
.ev-verbose     .ev-body  { color:#4b5563; font-size:.7rem; }
.ev-cancel      .ev-body  { color:#f87171; font-weight:600; }
.ev-specialist-spawned {
    background: linear-gradient(90deg,rgba(139,92,246,.15) 0%,transparent 100%);
    border-left: 3px solid #8b5cf6;
    border-radius: 0 8px 8px 0;
    margin: 6px 0;
}
.ev-specialist-spawned .ev-body { color:#c4b5fd; font-weight:600; }
.ev-specialist-preview .ev-body { color:#a78bfa; font-style:italic; }
.ev-done-banner {
    margin: 6px 0 2px;
    background: linear-gradient(90deg,rgba(34,197,94,.12) 0%,transparent 100%);
    border-left: 3px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 6px 10px;
}
.ev-done-banner .ev-body  { color:#4ade80; font-weight:700; font-size:.78rem; }

/* Agent section divider inside feed */
.ev-section {
    display:flex; align-items:center; gap:8px;
    margin: 8px 0 4px;
}
.ev-section-line { flex:1; height:1px; background:#1e2130; }
.ev-section-label {
    font-family:'Space Mono',monospace; font-size:.65rem;
    color:#374151; text-transform:uppercase; letter-spacing:.07em; white-space:nowrap;
}
/* search query highlight */
.ev-query {
    display:inline-block;
    background:#0d2137; color:#7dd3fc;
    border:1px solid #1e4a6e; border-radius:4px;
    padding:1px 6px; font-size:.68rem; margin-top:2px;
    font-family:'Space Mono',monospace;
}
/* output preview */
.ev-output-preview {
    background:#0d0f14; border:1px solid #1e2130; border-radius:6px;
    padding:5px 8px; margin-top:4px; font-size:.7rem; color:#6b7280;
    font-style:italic; line-height:1.5;
    overflow:hidden; max-height:60px;
}
.ev-chip {
    display:inline-block; background:#0d2137; color:#7dd3fc;
    border:1px solid #1e4a6e; border-radius:12px;
    padding:.1rem .45rem; font-size:.66rem; margin:.1rem .15rem;
}

.stButton > button {
    background: linear-gradient(135deg,#00d4ff,#7b5ef8) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important; letter-spacing: .05em !important;
    padding: .55rem 1.4rem !important; transition: opacity .2s !important;
}
.stButton > button:hover { opacity: .85 !important; }
.stButton > button:disabled { opacity: .4 !important; }

.topic-chip { display:inline-block; background:#1e2130; color:#9ca3af;
              border-radius:20px; padding:.22rem .7rem; font-size:.76rem; margin:.18rem; }

hr { border-color: #1e2130 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Provider / Model config
# ─────────────────────────────────────────────────────────────────
PROVIDERS: dict[str, dict] = {
    "🌐 Gemini (Google)": {
        "provider":  "gemini",
        "key_env":   "GEMINI_API_KEY",
        "key_label": "Gemini API Key",
        "key_link":  ("https://aistudio.google.com/apikey", "Google AI Studio — free"),
        "models":    PROVIDER_MODELS["gemini"],
        "need_key":  True,
    },
    "🤖 OpenAI": {
        "provider":  "openai",
        "key_env":   "OPENAI_API_KEY",
        "key_label": "OpenAI API Key",
        "key_link":  ("https://platform.openai.com/api-keys", "OpenAI Platform"),
        "models":    PROVIDER_MODELS["openai"],
        "need_key":  True,
    },
    "🧠 Anthropic (Claude)": {
        "provider":  "anthropic",
        "key_env":   "ANTHROPIC_API_KEY",
        "key_label": "Anthropic API Key",
        "key_link":  ("https://console.anthropic.com/", "Anthropic Console"),
        "models":    PROVIDER_MODELS["anthropic"],
        "need_key":  True,
    },
    "🏠 Ollama (Local)": {
        "provider":  "ollama",
        "key_env":   None,
        "key_label": None,
        "key_link":  ("https://ollama.ai", "Ollama — chạy local miễn phí"),
        "models":    PROVIDER_MODELS["ollama"],
        "need_key":  False,
    },
}

# ─────────────────────────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "results":       None,
    "is_running":    False,
    "stream_lines":  [],
    "elapsed":       0.0,
    "last_error":    "",
    "is_cancelled":  False,
    # ✦ agent_states giờ bao gồm cả "manager"
    "agent_states":  {
        "manager":    "idle",
        "researcher": "idle",
        "analyst":    "idle",
        "writer":     "idle",
    },
    "chat_history":  [],
    "chat_thinking": False,
    # ✦ v5: standalone chat (chưa có báo cáo)
    "standalone_chat_history":  [],
    "standalone_chat_thinking": False,
    "cancel_event":  None,
    "current_topic": "",
    "use_manager":        False,   # ✦ trạng thái toggle manager mode
    "last_delegation":    {},     # ✦ thông tin delegation gần nhất từ Manager
    "use_mcp":            True,   # ✦ MCP auto tool decision
    "use_context_agents": True,    # ✦ Context-Aware Dynamic Agents
    "specialist_info":    None,    # ✦ info về specialist đã spawn
    "mcp_ready_tools":    "",     # ✦ tên tools MCP đã chọn (pipe-separated)
    "hist_loaded":   False,
    "hist_list":     [],
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ─────────────────────────────────────────────────────────────────
# Stream log helpers
# ─────────────────────────────────────────────────────────────────

def _drain_queue(sq: queue.Queue) -> list[tuple[str, str]]:
    lines = []
    while True:
        try:
            lines.append(sq.get_nowait())
        except queue.Empty:
            break
    return lines


def _ts(t0: float) -> str:
    """Trả về timestamp dạng +M:SS tính từ t0."""
    import time as _time
    elapsed = _time.time() - t0
    m = int(elapsed // 60)
    s = int(elapsed % 60)
    return f"{m}:{s:02d}"


# Timestamp bắt đầu session — reset mỗi lần chạy
_feed_start: float = 0.0


def _e(text: str) -> str:
    """HTML-escape."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _render_activity_feed(lines: list[tuple[str, str]], start_time: float) -> str:
    """
    Render toàn bộ event stream thành Activity Feed dạng timeline.
    Mỗi event là một hàng có: timestamp · icon · mô tả chi tiết.
    """
    import time as _time
    import re as _re

    _NOISE = (
        "TokenUsage", "prompt_tokens", "completion_tokens",
        "[DEBUG]", "litellm.utils", "HTTP Request",
    )
    _AGENT_LABEL = {
        "manager":    ("👑", "Manager"),
        "researcher": ("🔍", "Researcher"),
        "analyst":    ("📊", "Analyst"),
        "writer":     ("✍️",  "Writer"),
    }
    _current_agent: list[str] = [""]
    _event_idx: list[int] = [0]
    rows: list[str] = []

    def _row(css: str, icon: str, body_html: str, ts_str: str = "") -> str:
        ts_html = f'<span class="ev-time">{_e(ts_str)}</span>' if ts_str else '<span class="ev-time"></span>'
        return (
            f'<div class="ev {css}">'
            f'{ts_html}'
            f'<span class="ev-icon">{icon}</span>'
            f'<span class="ev-body">{body_html}</span>'
            f'</div>'
        )

    def _section(agent_key: str) -> str:
        icon, label = _AGENT_LABEL.get(agent_key, ("🤖", agent_key.capitalize()))
        return (
            f'<div class="ev-section">'
            f'<div class="ev-section-line"></div>'
            f'<div class="ev-section-label">{icon} {label}</div>'
            f'<div class="ev-section-line"></div>'
            f'</div>'
        )

    # Ước lượng timestamp — chia đều trên toàn bộ lines
    total = len(lines)

    for idx, (msg_type, content) in enumerate(lines[-300:]):
        safe = _e(content)
        # ước lượng thời điểm event này xảy ra (linear interpolation)
        frac = idx / max(total - 1, 1)
        current_elapsed = frac * (_time.time() - start_time)
        m = int(current_elapsed // 60)
        s = int(current_elapsed % 60)
        ts = f"{m}:{s:02d}"

        # ── agent_active: section divider + start row ──────────────
        if msg_type == "agent_active":
            name = content.strip()
            if name != _current_agent[0]:
                _current_agent[0] = name
                rows.append(_section(name))
            icon, label = _AGENT_LABEL.get(name, ("🤖", name.capitalize()))
            if name == "manager":
                rows.append(_row("ev-manager", "👑",
                    f"<b>Manager Agent</b> khởi động — đang phân tích yêu cầu &amp; lên kế hoạch...", ts))
            else:
                rows.append(_row("ev-agent-start", icon,
                    f"<b>{label}</b> bắt đầu làm việc", ts))

        # ── task_done ──────────────────────────────────────────────
        elif msg_type == "task_done":
            parts_td = content.split("|||", 1)
            agent_done = parts_td[0].strip()
            preview    = parts_td[1].strip()[:200] if len(parts_td) > 1 else ""
            icon, label = _AGENT_LABEL.get(agent_done, ("✅", agent_done.capitalize()))
            preview_html = (
                f'<div class="ev-output-preview">{_e(preview)}…</div>' if preview else ""
            )
            rows.append(
                f'<div class="ev-done-banner">'
                f'<div class="ev-body">✅ <b>{label}</b> hoàn thành nhiệm vụ</div>'
                f'{preview_html}'
                f'</div>'
            )

        # ── manager_delegate ───────────────────────────────────────
        elif msg_type == "manager_delegate":
            segs = content.split("|||", 2)
            agent_label = segs[1].strip() if len(segs) > 1 else segs[0].strip()
            reason_raw  = segs[2].strip() if len(segs) > 2 else ""
            reason_part = reason_raw.split(" | Context: ")[0]
            ctx_part    = reason_raw.split(" | Context: ")[1] if " | Context: " in reason_raw else ""
            ctx_html = f'<div class="ev-sub">📎 Context: {_e(ctx_part[:120])}</div>' if ctx_part else ""
            rows.append(
                f'<div class="ev ev-delegate">'
                f'<span class="ev-time">{_e(ts)}</span>'
                f'<span class="ev-icon">👑</span>'
                f'<span class="ev-body">'
                f'Manager giao việc → <b>{_e(agent_label)}</b>'
                f'<div class="ev-sub">📋 {_e(reason_part[:200])}</div>'
                f'{ctx_html}'
                f'</span></div>'
            )

        # ── manager_mode ───────────────────────────────────────────
        elif msg_type == "manager_mode":
            rows.append(_row("ev-manager", "⚙️",
                "Chế độ <b>Hierarchical</b> — Manager Agent điều phối toàn bộ crew", ts))

        # ── specialist_spawned / context_profile_preview ───────────
        elif msg_type in ("specialist_spawned", "context_profile_preview"):
            segs      = content.split("|||", 2)
            domain    = segs[0].strip() if len(segs) > 0 else ""
            label     = segs[1].strip() if len(segs) > 1 else "Specialist"
            conf_raw  = segs[2].strip() if len(segs) > 2 else ""
            spawned   = (msg_type == "specialist_spawned")

            # Confidence badge
            try:
                conf_pct = int(float(conf_raw) * 100)
                conf_color = "#4ade80" if conf_pct >= 50 else "#fbbf24" if conf_pct >= 25 else "#94a3b8"
                conf_badge = (
                    f'<span style="font-size:.72rem;color:{conf_color};'
                    f'border:1px solid {conf_color};border-radius:4px;'
                    f'padding:1px 5px;margin-left:6px;">'
                    f'confidence {conf_pct}%</span>'
                )
            except (ValueError, TypeError):
                conf_badge = ""

            if spawned:
                # Thêm section divider riêng cho specialist
                rows.append(
                    f'<div class="ev-section">'
                    f'<div class="ev-section-line"></div>'
                    f'<div class="ev-section-label">🧩 Dynamic Agent</div>'
                    f'<div class="ev-section-line"></div>'
                    f'</div>'
                )
                rows.append(
                    f'<div class="ev ev-specialist-spawned">'
                    f'<span class="ev-time">{_e(ts)}</span>'
                    f'<span class="ev-icon">🧩</span>'
                    f'<span class="ev-body">'
                    f'<b>Dynamic Agent đã được tạo</b>{conf_badge}'
                    f'<div class="ev-sub">'
                    f'🎯 Domain phát hiện: <b>{_e(domain)}</b>'
                    f'</div>'
                    f'<div class="ev-sub">'
                    f'👤 Vai trò: {_e(label)}'
                    f'</div>'
                    f'<div class="ev-sub" style="color:#94a3b8;font-size:.72rem;">'
                    f'Lý do: Topic phù hợp với domain <b>{_e(domain)}</b> — '
                    f'hệ thống tự thêm chuyên gia để phân tích sâu hơn trước khi viết báo cáo.'
                    f'</div>'
                    f'</span></div>'
                )
            else:
                # context_profile_preview: chỉ dự đoán, chưa spawn
                if conf_raw == "0.0" or conf_raw == "0":
                    rows.append(_row(
                        "ev-verbose", "⚪",
                        "Không nhận dạng domain — dùng pipeline cơ bản (không thêm specialist)",
                        ts,
                    ))
                else:
                    rows.append(_row(
                        "ev-specialist-preview", "🔮",
                        f'Dự đoán specialist: <b>{_e(label)}</b> '
                        f'(domain: {_e(domain)}){conf_badge}',
                        ts,
                    ))

        # ── model_change ───────────────────────────────────────────
        elif msg_type == "model_change":
            rows.append(_row("ev-model", "🧠", f"Đang dùng model: <b>{safe}</b>", ts))

        # ── mcp_info ───────────────────────────────────────────────
        elif msg_type == "mcp_info":
            rows.append(_row("ev-mcp", "⚡", f"[MCP] {safe}", ts))

        elif msg_type == "mcp_install":
            rows.append(_row("ev-mcp", "📦", f"Đang cài: {safe}", ts))

        elif msg_type == "mcp_ready":
            chips = "".join(
                f'<span class="ev-chip">🔧 {_e(t.strip())}</span>'
                for t in content.split("|") if t.strip()
            )
            rows.append(_row("ev-mcp-ready", "✅", f"Tools sẵn sàng: {chips}", ts))

        # ── warning / error ────────────────────────────────────────
        elif msg_type == "warning":
            is_critical = any(k in content.lower() for k in (
                "ollama trả về rỗng", "none or empty", "context overflow",
                "rate limit", "connection", "timeout",
            ))
            if is_critical:
                rows.append(
                    f'<div class="ev ev-error">'
                    f'<span class="ev-time">{_e(ts)}</span>'
                    f'<span class="ev-icon">🔴</span>'
                    f'<span class="ev-body">{safe}</span>'
                    f'</div>'
                )
            else:
                rows.append(_row("ev-warning", "⚠️", safe, ts))

        # ── cancel ─────────────────────────────────────────────────
        elif msg_type == "cancel":
            rows.append(_row("ev-cancel", "⏹", f"<b>{safe}</b>", ts))

        # ── step — parse nội dung để hiển thị rõ hơn ──────────────
        elif msg_type == "step":
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                sl = _e(line)

                # Delegate tool call
                if "__DELEGATE__" in line:
                    continue  # đã xử lý qua manager_delegate

                # Tool use: "Tool: xxx" hoặc "Using tool"
                tool_match = _re.search(r"Tool:\s*(.+)", line, _re.IGNORECASE)
                if tool_match:
                    tool_name = tool_match.group(1).strip()
                    rows.append(_row("ev-tool", "🔧",
                        f"Gọi tool: <b>{_e(tool_name)}</b>", ts))
                    continue

                # Search query: "Input: xxx" hoặc có từ "search"
                if _re.search(r"\bInput:\s*", line, _re.IGNORECASE):
                    query = _re.sub(r"^.*?Input:\s*", "", line, flags=_re.IGNORECASE).strip()
                    rows.append(_row("ev-tool", "🔍",
                        f'Tìm kiếm: <span class="ev-query">{_e(query[:120])}</span>', ts))
                    continue

                # Thought / thinking
                if line.startswith("Thought:") or line.startswith("I need to") or line.startswith("I should"):
                    thought = _re.sub(r"^Thought:\s*", "", line).strip()
                    rows.append(_row("ev-thought", "💭", f"<i>{_e(thought[:180])}</i>", ts))
                    continue

                # Output / Final Answer preview
                if "Output:" in line or "Final Answer:" in line:
                    preview = _re.sub(r"^.*(Output:|Final Answer:)\s*", "", line).strip()
                    if preview:
                        rows.append(_row("ev-tool-result", "📄",
                            f'<span class="ev-output-preview">{_e(preview[:200])}</span>', ts))
                    continue

                # Delegation arrow "→"
                if "→" in line or "->" in line:
                    rows.append(_row("ev-delegate", "↩️", sl, ts))
                    continue

                # Generic step
                rows.append(_row("ev-step", "›", sl, ts))

        # ── verbose — chỉ những dòng có ý nghĩa ───────────────────
        elif msg_type == "verbose":
            if any(n in content for n in _NOISE):
                continue
            line = content.strip()
            if len(line) < 4:
                continue
            sl = _e(line)

            # Detect search queries in verbose
            if "search" in line.lower() and len(line) < 120:
                rows.append(_row("ev-tool", "🔍", f"Tìm: <b>{sl}</b>", ts))
            elif "error" in line.lower() or "exception" in line.lower():
                rows.append(
                    f'<div class="ev ev-error">'
                    f'<span class="ev-time">{_e(ts)}</span>'
                    f'<span class="ev-icon">❌</span>'
                    f'<span class="ev-body">{sl}</span>'
                    f'</div>'
                )
            else:
                rows.append(_row("ev-verbose", "·", sl, ""))

    if not rows:
        return ""

    body = "\n".join(rows)
    count = len([r for r in rows if 'ev-row' not in r])  # rough count
    return (
        f'<div class="activity-feed">'
        f'<div class="activity-feed-header">'
        f'<span class="dot"></span>'
        f'ACTIVITY FEED — {len(lines)} sự kiện'
        f'</div>'
        f'<div class="activity-feed-body" id="af-body">{body}</div>'
        f'</div>'
        f'<script>'
        f'(function(){{var b=document.getElementById("af-body");if(b)b.scrollTop=b.scrollHeight;}})();'
        f'</script>'
    )


# ─────────────────────────────────────────────────────────────────
# Worker thread
# ─────────────────────────────────────────────────────────────────

def _run_crew_worker(
    topic:              str,
    api_key:            str,
    serper_key:         str,
    model:              str,
    use_manager:        bool,
    ollama_url:         str,
    use_mcp:            bool,
    use_context_agents: bool,     # ✦ Context-Aware Dynamic Agents
    result_q:           queue.Queue,
    stream_q:           queue.Queue,
    cancel_event:       threading.Event,
) -> None:
    # ── Ollama: set env vars NGAY ĐẦU thread, trước mọi import ───
    if model.startswith("ollama"):   # bắt cả ollama/ lẫn ollama_chat/
        base = ollama_url.rstrip("/")
        os.environ["OLLAMA_BASE_URL"]   = base
        os.environ["OLLAMA_API_BASE"]   = base
        if not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = "ollama-local-no-key-needed"
        try:
            import litellm as _ll
            _ll.api_base = base
        except Exception:
            pass

    from crew import _ThreadAwareWriter
    original_stdout = sys.stdout
    writer = _ThreadAwareWriter(stream_q, original_stdout, threading.get_ident())
    sys.stdout = writer

    try:
        crew = ResearchCrew(
            api_key=api_key,
            model=model,
            serper_key=serper_key or None,
            stream_queue=stream_q,
            cancel_event=cancel_event,
            use_manager=use_manager,
            use_mcp=use_mcp,
            use_context_agents=use_context_agents,  # ✦ dynamic specialists
        )
        results = crew.run(topic)
        result_q.put(("ok", results))

    except CrewCancelledException:
        result_q.put(("cancelled", {}))
    except Exception:
        result_q.put(("error", traceback.format_exc()))
    finally:
        sys.stdout = original_stdout


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">⚡ CrewAI v4</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Research Agent — Manager Mode · Multi-provider · History</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── Provider selector ───────────────────────────────────────
    st.markdown("**🔌 Provider**")
    provider_name = st.selectbox(
        "provider", list(PROVIDERS.keys()),
        label_visibility="collapsed",
    )
    prov_cfg = PROVIDERS[provider_name]

    # ── API Key ─────────────────────────────────────────────────
    if prov_cfg["need_key"]:
        link_url, link_text = prov_cfg["key_link"]
        st.markdown(
            f'**🔑 {prov_cfg["key_label"]}**<br>'
            f'<a href="{link_url}" target="_blank" '
            f'style="font-size:.73rem;color:#4b9ef5;">🔗 {link_text}</a>',
            unsafe_allow_html=True,
        )
        api_key_input = st.text_input(
            "api_key", value=os.getenv(prov_cfg["key_env"], ""),
            type="password", label_visibility="collapsed",
            placeholder="sk-... / AIza... / ant-...",
        )
    else:
        st.markdown(
            f'<a href="{prov_cfg["key_link"][0]}" target="_blank" '
            f'style="font-size:.78rem;color:#4b9ef5;">🔗 {prov_cfg["key_link"][1]}</a><br>'
            '<span style="font-size:.73rem;color:#4b5563;">Không cần API key — chạy local</span>',
            unsafe_allow_html=True,
        )
        api_key_input = ""

    # ── Model selector ──────────────────────────────────────────
    st.markdown("**🧠 Model**")
    model_choice = st.selectbox(
        "model", prov_cfg["models"],
        label_visibility="collapsed",
    )
    # ✦ Ô nhập model tùy chỉnh (hữu ích cho Ollama với model mới pull về)
    custom_model = st.text_input(
        "custom_model",
        placeholder="Nhập tên model khác (vd: ollama_chat/llama3.2:3b)",
        label_visibility="collapsed",
        help="Điền vào đây để ghi đè dropdown — bỏ trống để dùng model đã chọn ở trên.",
    )
    if custom_model.strip():
        model_choice = custom_model.strip()
        st.markdown(
            f'<span style="font-size:.73rem;color:#f59e0b;">✏️ Dùng: {model_choice}</span>',
            unsafe_allow_html=True,
        )

    # ✦ Nếu là Ollama, cho phép đổi base URL (mặc định localhost:11434)
    if prov_cfg["provider"] == "ollama":
        st.markdown("**🔗 Ollama Base URL**")
        ollama_url = st.text_input(
            "ollama_url",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            label_visibility="collapsed",
        )
        if ollama_url.strip():
            os.environ["OLLAMA_BASE_URL"] = ollama_url.strip()

    st.markdown("---")

    # ── ✦ Manager Mode Toggle ───────────────────────────────────
    st.markdown("**⚙️ Chế độ hoạt động**")

    # Manager Agent yêu cầu model hỗ trợ tool calling.
    # ✦ PATCH v4.1: Đã mở khóa cho Ollama — hiển thị cảnh báo thay vì chặn.
    #   Model khuyến nghị: qwen2.5:7b, mistral-nemo, llama3.1, llama3.2:3b (mới nhất)
    _is_ollama = prov_cfg["provider"] == "ollama"
    _manager_disabled = st.session_state.is_running   # bỏ _is_ollama khỏi điều kiện disable

    use_manager_toggle = st.toggle(
        "👑 Bật Manager Agent",
        value=st.session_state.use_manager,
        disabled=_manager_disabled,
        help="Bật: Manager điều phối (Hierarchical). Tắt: Pipeline tuần tự (Sequential).",
    )
    st.session_state.use_manager = use_manager_toggle

    # ── Model Ollama khuyến nghị cho Manager Agent ───────────────
    _OLLAMA_MANAGER_RECOMMENDED = {
        "ollama_chat/qwen2.5:7b",
        "ollama_chat/qwen2.5",
        "ollama_chat/mistral-nemo",
        "ollama_chat/llama3.1",
        "ollama_chat/llama3.2",
        "ollama_chat/llama3:70b",
    }
    _current_model = st.session_state.get("selected_model", "")
    _ollama_model_ok = _current_model in _OLLAMA_MANAGER_RECOMMENDED

    if _is_ollama and use_manager_toggle:
        if _ollama_model_ok:
            st.markdown(f"""
            <div style="background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                        padding:.7rem .9rem;margin:.3rem 0 .5rem;">
                <div style="font-family:'Space Mono',monospace;font-size:.75rem;
                            font-weight:700;color:#4ade80;">✅ Manager Agent bật — model phù hợp</div>
                <div style="font-size:.72rem;color:#16a34a;line-height:1.55;margin-top:.3rem;">
                    <b>{_current_model}</b> hỗ trợ tool calling khá tốt.<br>
                    Nếu crew bị kẹt, hãy thử <b>mistral-nemo</b> hoặc <b>qwen2.5:7b</b>.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:#1a1500;border:1px solid #854d0e;border-radius:8px;
                        padding:.7rem .9rem;margin:.3rem 0 .5rem;">
                <div style="font-family:'Space Mono',monospace;font-size:.75rem;
                            font-weight:700;color:#fbbf24;">⚠️ Manager Agent với Ollama — rủi ro cao</div>
                <div style="font-size:.72rem;color:#d97706;line-height:1.55;margin-top:.3rem;">
                    <b>{_current_model or "Model hiện tại"}</b> có thể không hỗ trợ tool calling đúng cách —
                    Manager có thể in JSON thô thay vì gọi tool → crew bị kẹt.<br><br>
                    🏆 <b>Model khuyến nghị cho Manager + Ollama:</b><br>
                    &nbsp;&nbsp;• <code>ollama_chat/qwen2.5:7b</code> — tốt nhất (pull: ~4.7 GB)<br>
                    &nbsp;&nbsp;• <code>ollama_chat/mistral-nemo</code> — ổn định (pull: ~7.1 GB)<br>
                    &nbsp;&nbsp;• <code>ollama_chat/llama3.1</code> — chấp nhận được (pull: ~4.7 GB)<br><br>
                    💡 Chạy trong terminal: <code>ollama pull qwen2.5:7b</code>
                </div>
            </div>
            """, unsafe_allow_html=True)
    elif _is_ollama and not use_manager_toggle:
        st.markdown(
            '<span style="font-size:.75rem;color:#4b5563;">'
            '🔗 Sequential: Researcher → Analyst → Writer'
            '<br><span style="color:#6b7280;">💡 Bật Manager Agent để dùng Hierarchical mode '
            '(khuyến nghị: qwen2.5:7b hoặc mistral-nemo)</span></span>',
            unsafe_allow_html=True,
        )
    elif use_manager_toggle:
        st.markdown("""
        <div class="manager-box">
            <div class="manager-box-title">👑 Hierarchical Mode bật</div>
            <div class="manager-box-desc">
                Giám Đốc Nghiên Cứu sẽ điều phối toàn bộ crew,
                phân công nhiệm vụ và có thể yêu cầu làm lại
                nếu output chưa đạt chuẩn.<br><br>
                ⚠️ Tốn nhiều token hơn Sequential ~40–60%
                do Manager cần đọc và đánh giá mọi output.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(
            '<span style="font-size:.75rem;color:#4b5563;">'
            '🔗 Sequential: Researcher → Analyst → Writer</span>',
            unsafe_allow_html=True,
        )

    # ── Serper ──────────────────────────────────────────────────
    st.markdown("**🔍 Serper API Key** *(tùy chọn — web search)*")
    st.markdown(
        '<a href="https://serper.dev" target="_blank" '
        'style="font-size:.73rem;color:#4b9ef5;">🔗 serper.dev — miễn phí 2500 queries</a>',
        unsafe_allow_html=True,
    )
    serper_key_input = st.text_input(
        "serper_key", value=os.getenv("SERPER_API_KEY", ""),
        type="password", label_visibility="collapsed",
        placeholder="Bỏ trống → dùng DuckDuckGo miễn phí",
    )

    st.markdown("---")

    # ── ✦ MCP Auto Tool Decision ─────────────────────────────────
    st.markdown("**🔧 MCP Auto Tool**")
    use_mcp_toggle = st.toggle(
        "🤖 Tự động chọn tool theo topic",
        value=st.session_state.get("use_mcp", True),
        disabled=st.session_state.is_running,
        help=(
            "Bật: MCPToolManager phân tích topic → tự chọn + tải tool phù hợp.\n"
            "Tắt: Chỉ dùng Serper hoặc DuckDuckGo như cũ."
        ),
    )
    st.session_state.use_mcp = use_mcp_toggle

    st.markdown("---")

    # ── ✦ Context-Aware Dynamic Agents ──────────────────────────
    st.markdown("**🧠 Context-Aware Specialist**")
    use_ctx_toggle = st.toggle(
        "🎯 Tự động thêm Specialist theo topic",
        value=st.session_state.get("use_context_agents", True),
        disabled=st.session_state.is_running,
        help=(
            "Bật: Phân tích topic → tự thêm Agent chuyên biệt phù hợp\n"
            "(Tech / Finance / Healthcare / Climate / Geopolitics / ...)\n"
            "Tắt: Chỉ dùng pipeline cơ bản Researcher → Analyst → Writer."
        ),
    )
    st.session_state.use_context_agents = use_ctx_toggle

    # Preview specialist sẽ được dùng
    _topic_preview = st.session_state.get("current_topic", "")
    if use_ctx_toggle and _topic_preview and not st.session_state.is_running:
        try:
            # Tạo LLM nhẹ để preview_context dùng LLMTopicAnalyzer
            _preview_llm = None
            try:
                from crewai import LLM as _CLLM
                _preview_llm = _CLLM(
                    model=model_choice,
                    temperature=0.1,
                    **({"api_key": api_key_input} if api_key_input.strip() else {}),
                )
            except Exception:
                pass  # fallback về keyword nếu không tạo được LLM

            _pv = preview_context(_topic_preview, llm=_preview_llm)
            _conf_pct   = int(_pv["confidence"] * 100)
            _conf_color = "#4ade80" if _conf_pct >= 50 else "#fbbf24" if _conf_pct >= 25 else "#6b7280"

            if _conf_pct == 0:
                # Không nhận dạng được domain — hiện thông báo thân thiện
                st.markdown(
                    f'<div style="background:#0d1117;border:1px solid #1e2130;'
                    f'border-radius:8px;padding:.7rem .9rem;margin:.3rem 0;">'
                    f'<div style="font-family:monospace;font-size:.72rem;color:#6b7280;">'
                    f'🔎 Phân tích topic...</div>'
                    f'<div style="font-size:.78rem;color:#6b7280;margin-top:.3rem;">'
                    f'Không nhận dạng được domain cụ thể.<br>'
                    f'<span style="color:#4b5563;font-size:.7rem;">'
                    f'Pipeline cơ bản sẽ được dùng (không thêm specialist).</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="background:#0d1117;border:1px solid #1e2130;'
                    f'border-radius:8px;padding:.7rem .9rem;margin:.3rem 0;">'
                    f'<div style="font-family:monospace;font-size:.72rem;color:#00d4ff;">'
                    f'🎯 Specialist dự đoán:</div>'
                    f'<div style="font-size:.8rem;color:#e8eaf0;margin-top:.3rem;">'
                    f'{_pv["domain_label"]}</div>'
                    f'<div style="font-size:.7rem;color:#6b7280;margin-top:.2rem;">'
                    f'{_pv["agent_role"]}</div>'
                    f'<div style="font-size:.68rem;margin-top:.3rem;">'
                    f'<span style="color:{_conf_color}">confidence: {_conf_pct}%</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
        except Exception:
            pass

    if use_mcp_toggle:
        # Hiển thị registry tools
        try:
            from mcp_tool_manager import TOOL_REGISTRY
            chip_html = "".join(
                '<span class="mcp-tool-chip">' + ("\U0001f511 " if t.env_key else "") + t.name + "</span>"
                for t in TOOL_REGISTRY
            )
            st.markdown(
                f'<div class="mcp-panel">'
                f'<div class="mcp-panel-title">⚡ Tool Registry ({len(TOOL_REGISTRY)} tools)</div>'
                f'{chip_html}'
                f'<div style="font-size:.68rem;color:#4b6070;margin-top:.5rem;">'
                f'LLM sẽ chọn tool phù hợp nhất với từng topic.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        except ImportError:
            st.markdown(
                '<span style="font-size:.73rem;color:#4b5563;">'
                'mcp_tool_manager.py chưa được tìm thấy.</span>',
                unsafe_allow_html=True,
            )

        # Hiển thị tool đang dùng (nếu đã chạy)
        _mcp_ready = st.session_state.get("mcp_ready_tools", "")
        if _mcp_ready:
            chips = "".join(
                f'<span class="badge-mcp">🔧 {t.strip()}</span>'
                for t in _mcp_ready.split("|") if t.strip()
            )
            st.markdown(chips, unsafe_allow_html=True)
    else:
        st.markdown(
            '<span style="font-size:.73rem;color:#4b5563;">'
            '🔗 Dùng Serper / DuckDuckGo thủ công</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── ✦ Agent status cards ────────────────────────────────────
    st.markdown("**🤖 Agents**")

    # Manager card — chỉ hiển thị khi manager mode bật
    if use_manager_toggle:
        _mgr_state = st.session_state.agent_states.get("manager", "idle")
        _mgr_css   = ("manager-active" if _mgr_state == "active"
                      else ("manager-done" if _mgr_state == "done" else ""))
        # Lấy thông tin delegation gần nhất
        _last_dlg  = st.session_state.get("last_delegation", {})
        _dlg_html  = ""
        if _last_dlg and _last_dlg.get("agent_label"):
            _dlg_agent  = _last_dlg["agent_label"]
            _dlg_reason = _last_dlg.get("reason", "")[:120]
            _dlg_reason = _dlg_reason.split(" | Context:")[0]  # bỏ context khỏi card
            _dlg_html   = (
                f'<div style="margin-top:4px;font-size:.68rem;color:#fcd34d;">' 
                f'→ Giao cho <b>{_dlg_agent}</b></div>'
                f'<div style="font-size:.64rem;color:#92400e;margin-top:2px;line-height:1.4;">' 
                f'📋 {_dlg_reason}</div>'
            ) if _dlg_reason else (
                f'<div style="margin-top:4px;font-size:.68rem;color:#fcd34d;">' 
                f'→ Giao cho <b>{_dlg_agent}</b></div>'
            )
        _status_icons = {"idle": "⚪", "active": "🟡", "done": "🟢"}
        _status_text  = {"idle": "Chờ...", "active": "Đang điều phối...", "done": "Hoàn thành ✓"}
        st.markdown(f"""
        <div class="agent-card {_mgr_css}">
            <div class="agent-name manager-name">👑 Manager</div>
            {_dlg_html}
            <div class="agent-role">Giám sát & điều phối crew</div>
            <div class="agent-status">{_status_icons.get(_mgr_state,"⚪")} {_status_text.get(_mgr_state,"Chờ...")}</div>
        </div>
        """, unsafe_allow_html=True)

    _agent_info = {
        "researcher": ("🔍", "Researcher", "Thu thập + web search"),
        "analyst":    ("📊", "Analyst",    "Phân tích chiến lược"),
        "writer":     ("✍️",  "Writer",     "Viết báo cáo"),
    }
    _status_icons_w = {"idle": "⚪", "active": "🔵", "done": "🟢"}

    # Tìm bước cuối cùng của từng agent từ stream_lines
    def _last_action(agent_key: str) -> str:
        """Lấy action gần nhất của agent này từ stream."""
        lines = st.session_state.stream_lines
        _labels = {"researcher", "analyst", "writer", "manager"}
        current = None
        last_step = ""
        for msg_type, content in lines:
            if msg_type == "agent_active":
                current = content.strip()
            if current == agent_key and msg_type == "step":
                for l in content.splitlines():
                    l = l.strip()
                    if l and len(l) > 5:
                        last_step = l[:80]
        return last_step

    def _step_count(agent_key: str) -> int:
        lines = st.session_state.stream_lines
        current = None
        count = 0
        for msg_type, content in lines:
            if msg_type == "agent_active":
                current = content.strip()
            if current == agent_key and msg_type == "step":
                count += 1
        return count

    for _k, (_icon, _name, _role) in _agent_info.items():
        _state   = st.session_state.agent_states.get(_k, "idle")
        _css_cls = "active" if _state == "active" else ("done" if _state == "done" else "")

        _status_line = {
            "idle":   "⚪ Chờ...",
            "active": "🔵 Đang làm việc...",
            "done":   "🟢 Hoàn thành ✓",
        }.get(_state, "⚪ Chờ...")

        # Thêm detail khi active hoặc done
        _extra_html = ""
        if _state in ("active", "done"):
            _la  = _last_action(_k)
            _cnt = _step_count(_k)
            if _cnt:
                _extra_html += f'<div style="font-size:.64rem;color:#374151;margin-top:3px;">{_cnt} bước xử lý</div>'
            if _la:
                # Detect loại action
                if "Tool:" in _la or "tool" in _la.lower():
                    _extra_html += f'<div style="font-size:.63rem;color:#34d399;margin-top:2px;">🔧 {_la}</div>'
                elif "Input:" in _la or "search" in _la.lower():
                    _extra_html += f'<div style="font-size:.63rem;color:#7dd3fc;margin-top:2px;">🔍 {_la}</div>'
                elif "Thought:" in _la:
                    _extra_html += f'<div style="font-size:.63rem;color:#6b7280;font-style:italic;margin-top:2px;">💭 {_la}</div>'
                else:
                    _extra_html += f'<div style="font-size:.63rem;color:#6b7280;margin-top:2px;">{_la}</div>'

        st.markdown(f"""
        <div class="agent-card {_css_cls}">
            <div class="agent-name">{_icon} {_name}</div>
            <div class="agent-role">{_role}</div>
            <div class="agent-status">{_status_line}</div>
            {_extra_html}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Lịch sử báo cáo ─────────────────────────────────────────
    st.markdown("**📂 Lịch sử báo cáo**")

    if st.button("🔄 Tải lịch sử", use_container_width=True):
        st.session_state.hist_list   = list_reports(20)
        st.session_state.hist_loaded = True

    if st.session_state.hist_loaded:
        hist = st.session_state.hist_list
        if not hist:
            st.markdown(
                '<span style="font-size:.75rem;color:#4b5563">Chưa có báo cáo nào.</span>',
                unsafe_allow_html=True,
            )
        else:
            for item in hist:
                ts  = item["created_at"][:16].replace("T", " ")
                wc  = item["word_count"]
                web = "🌐" if item["used_search"] else "🧠"
                col_l, col_r = st.columns([5, 1])
                with col_l:
                    if st.button(
                        f"{web} {item['topic'][:32]}\n{ts} · {wc} từ",
                        key=f"hist_{item['filename']}",
                        use_container_width=True,
                    ):
                        loaded = load_report(item["filename"])
                        if loaded:
                            st.session_state.results       = loaded
                            st.session_state.elapsed       = loaded.get("elapsed", 0)
                            st.session_state.current_topic = loaded.get("topic", "")
                            st.session_state.chat_history  = []
                            st.session_state.last_error    = ""
                            st.rerun()
                with col_r:
                    if st.button("🗑", key=f"del_{item['filename']}", help="Xóa"):
                        delete_report(item["filename"])
                        st.session_state.hist_list = list_reports(20)
                        st.rerun()

    st.markdown("---")

    # ── Info footer ─────────────────────────────────────────────
    if use_manager_toggle:
        st.markdown("""
        <div style="font-size:.73rem;color:#4b5563;line-height:1.7;">
        👑 <b>Process:</b> Hierarchical<br>
        🔗 Manager → Researcher, Analyst, Writer<br>
        🔍 Web search: SerperDev / DuckDuckGo<br>
        ⏹ Có thể dừng giữa chừng<br>
        💬 Follow-up chat (direct LLM)<br>
        📄 Export: .md · .html · .txt<br>
        ⚠️ Token cao hơn Sequential ~40-60%
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="font-size:.73rem;color:#4b5563;line-height:1.7;">
        💡 <b>Process:</b> Sequential<br>
        🔗 Researcher → Analyst → Writer<br>
        🔍 Web search: SerperDev / DuckDuckGo<br>
        ⏹ Có thể dừng giữa chừng<br>
        💬 Follow-up chat (direct LLM)<br>
        📄 Export: .md · .html · .txt
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Main area: Header + Input
# ─────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🚀 AI Research Agent v4</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">CrewAI × Manager Agent · Multi-provider · Web Search · Follow-up Chat · History</div>',
    unsafe_allow_html=True,
)

col_input, col_run, col_stop = st.columns([4, 1, 1])
with col_input:
    topic = st.text_input(
        "topic", placeholder="Ví dụ: Thị trường AI tại Việt Nam năm 2025",
        label_visibility="collapsed",
    )
with col_run:
    run_btn = st.button(
        "▶ Chạy", use_container_width=True,
        disabled=st.session_state.is_running,
    )
with col_stop:
    stop_btn = st.button(
        "⏹ Dừng", use_container_width=True,
        disabled=not st.session_state.is_running,
    )

suggestions = [
    "Thị trường EV Đông Nam Á", "Generative AI trong giáo dục",
    "Fintech Việt Nam 2025", "Năng lượng tái tạo", "E-commerce cross-border",
    "Semiconductor supply chain",
]
st.markdown(
    "**Gợi ý:** " + " ".join(f'<span class="topic-chip">{s}</span>' for s in suggestions),
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Cancel handler ────────────────────────────────────────────────
if stop_btn and st.session_state.is_running:
    if st.session_state.cancel_event is not None:
        st.session_state.cancel_event.set()
    st.session_state.stream_lines.append(("cancel", "Đang dừng... chờ agent hoàn thành bước hiện tại"))
    st.rerun()

# ── Error display ─────────────────────────────────────────────────
if st.session_state.last_error:
    st.markdown("### ❌ Đã xảy ra lỗi")
    st.markdown(
        f'<div class="error-box">{st.session_state.last_error}</div>',
        unsafe_allow_html=True,
    )
    if st.button("🗑️ Xóa thông báo lỗi"):
        st.session_state.last_error = ""
        st.rerun()
    st.markdown("---")

# ── Cancelled notice ──────────────────────────────────────────────
if st.session_state.is_cancelled and not st.session_state.is_running:
    st.markdown(
        '<span class="badge-cancel">⏹ Đã hủy bởi người dùng</span>',
        unsafe_allow_html=True,
    )
    st.markdown("---")


# ─────────────────────────────────────────────────────────────────
# Run button handler
# ─────────────────────────────────────────────────────────────────
if run_btn:
    if prov_cfg["need_key"] and not api_key_input.strip():
        st.error(f"⛔ Vui lòng nhập {prov_cfg['key_label']} ở sidebar.")
    elif not topic.strip():
        st.error("⛔ Vui lòng nhập chủ đề cần nghiên cứu.")
    else:
        cancel_ev = threading.Event()
        st.session_state.results      = None
        st.session_state.stream_lines = []
        st.session_state.last_error   = ""
        st.session_state.is_running   = True
        st.session_state.is_cancelled = False
        st.session_state.agent_states = {
            "manager": "idle", "researcher": "idle",
            "analyst": "idle", "writer": "idle",
        }
        st.session_state.chat_history  = []
        st.session_state.cancel_event  = cancel_ev
        st.session_state.current_topic = topic.strip()
        st.session_state["mcp_ready_tools"] = ""  # ✦ reset MCP tools display
        st.session_state["specialist_info"] = None   # ✦ reset specialist info

        result_q   = queue.Queue()
        stream_q   = queue.Queue(maxsize=500)
        start_time = time.time()
        st.session_state["_run_start_time"] = start_time
        _use_mgr   = st.session_state.use_manager
        _use_mcp   = st.session_state.get("use_mcp", True)
        _use_ctx   = st.session_state.get("use_context_agents", True)  # ✦
        # Lấy Ollama URL từ env (đã được set khi user nhập ở sidebar)
        _ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

        worker = threading.Thread(
            target=_run_crew_worker,
            args=(
                topic.strip(),
                api_key_input,
                serper_key_input,
                model_choice,
                _use_mgr,
                _ollama_url,
                _use_mcp,
                _use_ctx,           # ✦ Context-Aware Dynamic Agents
                result_q,
                stream_q,
                cancel_ev,
            ),
            daemon=True,
        )
        worker.start()

        # ── Live streaming UI ─────────────────────────────────
        # ✦ Progress map thêm "manager"
        _agent_progress = {
            "manager":    (0.03, "👑 Manager đang điều phối..."),
            "researcher": (0.10, "🔍 Researcher đang tìm kiếm web..."),
            "analyst":    (0.50, "📊 Analyst đang phân tích chiến lược..."),
            "writer":     (0.78, "✍️ Writer đang soạn báo cáo..."),
        }
        progress_bar    = st.progress(0, text="🔄 Khởi tạo crew...")
        log_placeholder = st.empty()

        while worker.is_alive():
            new_lines = _drain_queue(stream_q)
            if new_lines:
                st.session_state.stream_lines.extend(new_lines)
                for msg_type, content in new_lines:
                    if msg_type == "agent_active":
                        agent_name = content.strip()
                        # Đánh dấu agent trước là done
                        for k in st.session_state.agent_states:
                            if st.session_state.agent_states[k] == "active":
                                st.session_state.agent_states[k] = "done"
                        if agent_name in st.session_state.agent_states:
                            st.session_state.agent_states[agent_name] = "active"
                    elif msg_type == "manager_delegate":
                        # Manager vừa giao việc cho một agent → đánh dấu active
                        segs = content.split("|||", 2)
                        delegated_key = segs[0].strip() if segs else ""
                        if delegated_key in st.session_state.agent_states:
                            for k in st.session_state.agent_states:
                                if st.session_state.agent_states[k] == "active":
                                    st.session_state.agent_states[k] = "done"
                            st.session_state.agent_states[delegated_key] = "active"
                        # Lưu thông tin delegation để hiển thị trên Manager card
                        segs2 = content.split("|||", 2)
                        st.session_state["last_delegation"] = {
                            "agent_key":   segs2[0].strip() if len(segs2) > 0 else "",
                            "agent_label": segs2[1].strip() if len(segs2) > 1 else "",
                            "reason":      segs2[2].strip() if len(segs2) > 2 else "",
                        }
                    elif msg_type == "task_done":
                        agent_done = content.split("|||")[0].strip()
                        if agent_done in st.session_state.agent_states:
                            st.session_state.agent_states[agent_done] = "done"
                    elif msg_type == "mcp_ready":
                        # Lưu tên tools đã được MCP chọn để hiển thị sidebar
                        st.session_state["mcp_ready_tools"] = content
                    elif msg_type in ("specialist_spawned", "context_profile_preview"):
                        # Specialist agent info
                        segs = content.split("|||", 2)
                        domain     = segs[0].strip() if len(segs) > 0 else ""
                        label      = segs[1].strip() if len(segs) > 1 else "Specialist"
                        confidence = segs[2].strip() if len(segs) > 2 else ""
                        spawned    = (msg_type == "specialist_spawned")
                        st.session_state["specialist_info"] = {
                            "domain": domain, "label": label,
                            "confidence": confidence, "spawned": spawned,
                        }
                        if spawned and domain not in st.session_state.agent_states:
                            st.session_state.agent_states[domain] = "idle"

            elapsed = time.time() - start_time
            active  = next(
                (k for k, v in st.session_state.agent_states.items() if v == "active"),
                None,
            )
            if active:
                base_pct, label = _agent_progress.get(active, (0.1, "🔄 Đang xử lý..."))
                sim_pct = base_pct + min(0.35, elapsed / 180 * 0.35)
                progress_bar.progress(min(0.93, sim_pct), text=label)
            else:
                progress_bar.progress(min(0.12, elapsed / 180), text="🔄 Khởi động agents...")

            _t0 = st.session_state.get("_run_start_time", start_time)
            html_feed = _render_activity_feed(st.session_state.stream_lines, _t0)
            if html_feed:
                log_placeholder.markdown(html_feed, unsafe_allow_html=True)
            time.sleep(0.35)

        # ── Lấy kết quả ──────────────────────────────────────
        final_lines = _drain_queue(stream_q)
        st.session_state.stream_lines.extend(final_lines)

        status, payload = result_q.get()
        st.session_state.is_running = False

        if status == "ok":
            for k in st.session_state.agent_states:
                st.session_state.agent_states[k] = "done"
            progress_bar.progress(1.0, text="✅ Hoàn thành!")
            st.session_state.results = payload
            st.session_state.elapsed = time.time() - start_time
            try:
                save_report(topic.strip(), payload, st.session_state.elapsed)
            except Exception:
                pass

        elif status == "cancelled":
            progress_bar.empty()
            log_placeholder.empty()
            st.session_state.is_cancelled = True

        else:
            progress_bar.empty()
            log_placeholder.empty()
            st.session_state.last_error = payload

        st.rerun()


# ─────────────────────────────────────────────────────────────────
# Results display
# ─────────────────────────────────────────────────────────────────
if st.session_state.results:
    results   = st.session_state.results
    elapsed   = st.session_state.elapsed
    topic_now = st.session_state.current_topic or results.get("topic", "")
    wc        = len(results.get("report", "").split())
    used_web  = results.get("used_search", False)
    model_u   = results.get("model", model_choice)
    mgr_used  = results.get("use_manager", False)

    # ✦ Badges — thêm badge chế độ
    badge_mode = (
        '<span class="badge-manager">👑 Manager Mode</span>'
        if mgr_used else
        '<span class="badge-seq">🔗 Sequential Mode</span>'
    )
    badge_search = (
        '<span class="badge-search">🌐 Web Search bật</span>'
        if used_web else
        '<span class="badge-llm">🧠 LLM Knowledge</span>'
    )
    st.markdown(
        f'{badge_mode} &nbsp; {badge_search} &nbsp; '
        f'<span style="font-size:.78rem;color:#6b7280;">model: {model_u}</span>',
        unsafe_allow_html=True,
    )

    # ✦ Metrics — hiển thị số agents tương ứng
    num_agents = "4" if mgr_used else "3"
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">{num_agents}</div>
            <div class="metric-label">Agents</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{wc:,}</div>
            <div class="metric-label">Từ</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{elapsed:.0f}s</div>
            <div class="metric-label">Thời gian</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{"✓" if used_web else "—"}</div>
            <div class="metric-label">Web Data</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────
    tab_report, tab_research, tab_analysis, tab_chat, tab_logs = st.tabs([
        "📄 Báo cáo", "🔍 Nghiên cứu", "📊 Phân tích", "💬 Hỏi thêm", "🖥️ Logs",
    ])

    # ── Tab: Báo cáo ─────────────────────────────────────────
    with tab_report:
        report_text = results.get("report", "")
        export_col1, export_col2, export_col3 = st.columns(3)
        with export_col1:
            st.download_button(
                "⬇️ Tải .md", data=report_text,
                file_name=f"report_{int(time.time())}.md",
                mime="text/markdown", use_container_width=True,
            )
        with export_col2:
            html_content = report_to_html(report_text, topic_now, model_u, elapsed)
            st.download_button(
                "⬇️ Tải .html", data=html_content,
                file_name=f"report_{int(time.time())}.html",
                mime="text/html", use_container_width=True,
            )
        with export_col3:
            import re as _re
            plain = _re.sub(r"[#*`>\[\]_~]", "", report_text)
            st.download_button(
                "⬇️ Tải .txt", data=plain,
                file_name=f"report_{int(time.time())}.txt",
                mime="text/plain", use_container_width=True,
            )
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(report_text)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab: Nghiên cứu ──────────────────────────────────────
    with tab_research:
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(results.get("research", ""))
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab: Phân tích ───────────────────────────────────────
    with tab_analysis:
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(results.get("analysis", ""))
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab: Follow-up Chat ──────────────────────────────────
    with tab_chat:
        st.markdown("Hỏi thêm về báo cáo — hoặc hỏi bất cứ điều gì, AI sẽ tự nhận diện.")

        # ✦ v5: CSS mode badge cho chat
        st.markdown("""
        <style>
        .chat-mode-report  { display:inline-block; background:#064e3b; color:#6ee7b7;
                             border:1px solid #065f46; border-radius:20px;
                             padding:.15rem .6rem; font-size:.7rem; font-weight:600; margin-bottom:.4rem; }
        .chat-mode-general { display:inline-block; background:#1e1b4b; color:#a5b4fc;
                             border:1px solid #312e81; border-radius:20px;
                             padding:.15rem .6rem; font-size:.7rem; font-weight:600; margin-bottom:.4rem; }
        .chat-mode-mixed   { display:inline-block; background:#1a1500; color:#fcd34d;
                             border:1px solid #78350f; border-radius:20px;
                             padding:.15rem .6rem; font-size:.7rem; font-weight:600; margin-bottom:.4rem; }
        </style>
        """, unsafe_allow_html=True)

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-label-user">Bạn</div>'
                    f'<div class="chat-msg-user">{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                # ✦ v5: hiển thị badge mode nếu có
                mode_label = msg.get("mode", "")
                mode_html = ""
                if mode_label == "report":
                    mode_html = '<span class="chat-mode-report">📄 Từ báo cáo</span><br>'
                elif mode_label == "general":
                    mode_html = '<span class="chat-mode-general">🧠 Kiến thức chung</span><br>'
                elif mode_label == "mixed":
                    mode_html = '<span class="chat-mode-mixed">🔀 Kết hợp</span><br>'
                st.markdown(
                    f'<div class="chat-label-ai">🤖 Agent</div>'
                    f'<div class="chat-msg-ai">{mode_html}{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

        chat_col, btn_col = st.columns([5, 1])
        with chat_col:
            followup_q = st.text_input(
                "followup", label_visibility="collapsed",
                placeholder="Hỏi về báo cáo, hoặc bất kỳ điều gì khác...",
                disabled=st.session_state.chat_thinking,
                key="followup_input",
            )
        with btn_col:
            ask_btn = st.button(
                "Hỏi",
                disabled=st.session_state.chat_thinking or not followup_q.strip(),
                use_container_width=True,
            )

        if ask_btn and followup_q.strip():
            st.session_state.chat_history.append({"role": "user", "content": followup_q})
            st.session_state.chat_thinking = True

            # ✦ v5: preview mode trước khi gọi LLM (hiển thị spinner phù hợp)
            _preview_mode = detect_question_mode(
                followup_q,
                topic_now,
                has_report=bool(results.get("report", "")),
            )
            _spinner_text = {
                "report":  "📄 Đang tìm trong báo cáo...",
                "general": "🧠 Đang suy nghĩ...",
                "mixed":   "🔀 Đang phân tích...",
            }.get(_preview_mode, "🤔 Đang xử lý...")

            with st.spinner(_spinner_text):
                answer_text, answer_mode = followup_answer(
                    question=followup_q,
                    report=results.get("report", "") + "\n\n" + results.get("research", ""),
                    topic=topic_now,
                    model=model_u,
                    api_key=api_key_input,
                    chat_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.chat_history[:-1]
                    ],
                )
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer_text,
                "mode": answer_mode,
            })
            st.session_state.chat_thinking = False
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Xóa lịch sử chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()

    # ── Tab: Logs ────────────────────────────────────────────
    with tab_logs:
        st.markdown("**Activity Feed — toàn bộ quá trình chạy:**")
        _t0_log = st.session_state.get("_run_start_time", time.time())
        feed_html = _render_activity_feed(st.session_state.stream_lines, _t0_log)
        if feed_html:
            st.markdown(feed_html, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="activity-feed"><div class="activity-feed-header">'
                '<span style="color:#4b5563">(Chưa có dữ liệu log)</span>'
                '</div></div>',
                unsafe_allow_html=True,
            )

# ── Empty state + Standalone AI Chat ──────────────────────────────
elif not st.session_state.is_running and not st.session_state.last_error and not st.session_state.is_cancelled:
    mode_line = (
        "👑 Manager Agent bật — Hierarchical Process"
        if st.session_state.use_manager else
        "🔗 Sequential: Researcher → Analyst → Writer"
    )
    st.markdown(f"""
    <div style="text-align:center;padding:2rem 2rem 1.5rem;color:#374151;">
        <div style="font-size:2.4rem;margin-bottom:.6rem;">
            {"👑" if st.session_state.use_manager else "🤖"}
        </div>
        <div style="font-family:'Space Mono',monospace;font-size:.95rem;color:#4b5563;">
            Nhập chủ đề và nhấn ▶ Chạy để bắt đầu
        </div>
        <div style="font-size:.83rem;color:#374151;margin-top:.4rem;">
            {mode_line}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ✦ v5: Standalone AI Chat — chat tự do khi chưa có báo cáo
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:.5rem;">
        <span style="font-family:'Space Mono',monospace;font-size:.9rem;
                     font-weight:700;color:#7b5ef8;">💬 Hỏi AI bất cứ điều gì</span>
        <span style="font-size:.72rem;color:#4b5563;background:#13151c;
                     border:1px solid #1e2130;border-radius:20px;
                     padding:.15rem .6rem;">Không cần chạy báo cáo</span>
    </div>
    <div style="font-size:.78rem;color:#4b5563;margin-bottom:.8rem;">
        Hỏi về lập trình, phân tích, dịch thuật, toán học, hay bất kỳ chủ đề nào.
        AI sẽ trả lời ngay bằng kiến thức chung.
    </div>
    """, unsafe_allow_html=True)

    # Hiển thị lịch sử standalone chat
    for msg in st.session_state.standalone_chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-label-user">Bạn</div>'
                f'<div class="chat-msg-user">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-label-ai">🧠 AI Assistant</div>'
                f'<div class="chat-msg-ai">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # ✦ Gợi ý câu hỏi nhanh
    _quick_questions = [
        "Python đọc file CSV như thế nào?",
        "Giải thích Large Language Model",
        "Dịch: The quick brown fox",
        "Viết regex kiểm tra email",
        "SWOT analysis là gì?",
        "Tóm tắt blockchain trong 3 câu",
    ]

    if not st.session_state.standalone_chat_history:
        st.markdown(
            "**Gợi ý:** " + " ".join(
                f'<span class="topic-chip" style="cursor:pointer;">{q}</span>'
                for q in _quick_questions
            ),
            unsafe_allow_html=True,
        )
        st.markdown("")

    # Input + nút Hỏi
    _sc_col, _sc_btn_col = st.columns([5, 1])
    with _sc_col:
        standalone_q = st.text_input(
            "standalone_chat",
            label_visibility="collapsed",
            placeholder="Hỏi về lập trình, phân tích, dịch thuật...",
            disabled=st.session_state.standalone_chat_thinking,
            key="standalone_chat_input",
        )
    with _sc_btn_col:
        standalone_ask_btn = st.button(
            "Hỏi",
            disabled=(
                st.session_state.standalone_chat_thinking
                or not standalone_q.strip()
            ),
            use_container_width=True,
            key="standalone_ask",
        )

    # Xử lý khi nhấn Hỏi
    if standalone_ask_btn and standalone_q.strip():
        # Kiểm tra API key
        if prov_cfg["need_key"] and not api_key_input.strip():
            st.error(f"⛔ Vui lòng nhập {prov_cfg['key_label']} ở sidebar để dùng AI Chat.")
        else:
            st.session_state.standalone_chat_history.append({
                "role": "user",
                "content": standalone_q,
            })
            st.session_state.standalone_chat_thinking = True
            with st.spinner("🧠 Đang suy nghĩ..."):
                sa_answer = answer_standalone(
                    question=standalone_q,
                    model=model_choice,
                    api_key=api_key_input,
                    chat_history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.standalone_chat_history[:-1]
                    ],
                )
            st.session_state.standalone_chat_history.append({
                "role": "assistant",
                "content": sa_answer,
            })
            st.session_state.standalone_chat_thinking = False
            st.rerun()

    if st.session_state.standalone_chat_history:
        if st.button("🗑️ Xóa chat", key="clear_standalone_chat"):
            st.session_state.standalone_chat_history = []
            st.rerun()
