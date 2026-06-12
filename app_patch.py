"""
app_patch.py — Hướng dẫn tích hợp Context-Aware Dynamic Agents vào app.py
══════════════════════════════════════════════════════════════════════════════
File này KHÔNG chạy trực tiếp. Đây là hướng dẫn patch cụ thể + đoạn code
thay thế cho app.py.

Tổng cộng cần sửa 4 chỗ trong app.py:
  [1] Thay import ResearchCrew → ExtendedResearchCrew
  [2] Thêm state cho context agents vào session_state defaults
  [3] Thêm toggle "Bật Specialist Agent" vào sidebar
  [4] Thêm handler cho events specialist_spawned và context_profile_preview
      trong stream processing loop
  [5] Thêm CSS cho specialist card + extend agent_states khi run_btn pressed
══════════════════════════════════════════════════════════════════════════════
"""

# ══════════════════════════════════════════════════════════════
# [1] SỬA DÒNG 30 trong app.py
# ══════════════════════════════════════════════════════════════
# TÌM:
#   from crew     import ResearchCrew, CrewCancelledException, PROVIDER_MODELS
#
# THAY BẰNG:
# ---
PATCH_1_OLD = "from crew     import ResearchCrew, CrewCancelledException, PROVIDER_MODELS"
PATCH_1_NEW = """\
from crew          import CrewCancelledException, PROVIDER_MODELS
from crew_extended import ExtendedResearchCrew as ResearchCrew, preview_context\
"""
# ---

# ══════════════════════════════════════════════════════════════
# [2] THÊM vào session_state defaults (tìm khối "use_mcp")
# ══════════════════════════════════════════════════════════════
# TÌM (gần dòng 275):
#   "use_mcp":            True,   # ✦ MCP auto tool decision
#
# THÊM SAU dòng đó:
PATCH_2_ADD_AFTER = '"use_mcp":            True,   # ✦ MCP auto tool decision'
PATCH_2_INSERT = """\
    "use_context_agents": True,    # ✦ Context-Aware Dynamic Agents
    "specialist_info":    None,    # ✦ info về specialist đã spawn\
"""

# ══════════════════════════════════════════════════════════════
# [3] THÊM toggle vào sidebar (sau khối use_mcp_toggle)
# ══════════════════════════════════════════════════════════════
# TÌM dòng này trong app.py (sau phần MCP toggle, gần dòng 629):
#     st.session_state.use_mcp = use_mcp_toggle
#
# THÊM SAU:
PATCH_3_ADD_AFTER = "    st.session_state.use_mcp = use_mcp_toggle"
PATCH_3_INSERT = """\

    st.markdown(\"---\")

    # ── ✦ Context-Aware Dynamic Agents ──────────────────────────
    st.markdown(\"**🧠 Context-Aware Specialist**\")
    use_ctx_toggle = st.toggle(
        \"🎯 Tự động thêm Specialist theo topic\",
        value=st.session_state.get(\"use_context_agents\", True),
        disabled=st.session_state.is_running,
        help=(
            \"Bật: Phân tích topic → tự thêm Agent chuyên biệt phù hợp\\n\"
            \"(Tech / Finance / Healthcare / Climate / Geopolitics / ...)\\n\"
            \"Tắt: Chỉ dùng pipeline cơ bản Researcher → Analyst → Writer.\"
        ),
    )
    st.session_state.use_context_agents = use_ctx_toggle

    # Preview specialist sẽ được dùng
    _topic_preview = st.session_state.get(\"current_topic\", \"\") or topic.strip()
    if use_ctx_toggle and _topic_preview and not st.session_state.is_running:
        try:
            _pv = preview_context(_topic_preview)
            _conf_pct = int(_pv[\"confidence\"] * 100)
            _conf_color = \"#4ade80\" if _conf_pct >= 50 else \"#fbbf24\" if _conf_pct >= 25 else \"#6b7280\"
            st.markdown(
                f'<div style=\"background:#0d1117;border:1px solid #1e2130;'
                f'border-radius:8px;padding:.7rem .9rem;margin:.3rem 0;\">'
                f'<div style=\"font-family:monospace;font-size:.72rem;color:#00d4ff;\">'
                f'🎯 Specialist được dự đoán:</div>'
                f'<div style=\"font-size:.8rem;color:#e8eaf0;margin-top:.3rem;\">'
                f'{_pv[\"domain_label\"]}</div>'
                f'<div style=\"font-size:.7rem;color:#6b7280;margin-top:.2rem;\">'
                f'{_pv[\"agent_role\"]}</div>'
                f'<div style=\"font-size:.68rem;margin-top:.3rem;\">'
                f'<span style=\"color:{_conf_color}\">confidence: {_conf_pct}%</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        except Exception:
            pass\
"""

# ══════════════════════════════════════════════════════════════
# [4] THÊM handler vào stream processing loop
# ══════════════════════════════════════════════════════════════
# TÌM trong vòng lặp while worker.is_alive() (khoảng dòng 955):
#     elif msg_type == "mcp_ready":
#         # Lưu tên tools đã được MCP chọn để hiển thị sidebar
#         st.session_state["mcp_ready_tools"] = content
#
# THÊM SAU:
PATCH_4_ADD_AFTER = '''\
                    elif msg_type == "mcp_ready":
                        # Lưu tên tools đã được MCP chọn để hiển thị sidebar
                        st.session_state["mcp_ready_tools"] = content'''

PATCH_4_INSERT = """\
                    elif msg_type in ("specialist_spawned", "context_profile_preview"):
                        # Domain / specialist info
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
                            st.session_state.agent_states[domain] = "idle"\
"""

# ══════════════════════════════════════════════════════════════
# [5] SỬA agent_states initialization khi nhấn Run
# ══════════════════════════════════════════════════════════════
# TÌM (khoảng dòng 876):
#         st.session_state.agent_states = {
#             "manager": "idle", "researcher": "idle",
#             "analyst": "idle", "writer": "idle",
#         }
#
# THAY BẰNG:
PATCH_5_OLD = """\
        st.session_state.agent_states = {
            "manager": "idle", "researcher": "idle",
            "analyst": "idle", "writer": "idle",
        }\
"""
PATCH_5_NEW = """\
        st.session_state.agent_states = {
            "manager": "idle", "researcher": "idle",
            "analyst": "idle", "writer": "idle",
        }
        st.session_state["specialist_info"] = None  # ✦ reset specialist info\
"""

# ══════════════════════════════════════════════════════════════
# [6] THÊM use_context_agents vào _run_crew_worker call
# ══════════════════════════════════════════════════════════════
# TÌM trong _run_crew_worker function (dòng ~421):
#         crew = ResearchCrew(
#             api_key=api_key,
#             model=model,
#             serper_key=serper_key or None,
#             stream_queue=stream_q,
#             cancel_event=cancel_event,
#             use_manager=use_manager,
#             use_mcp=use_mcp,
#         )
#
# Hàm _run_crew_worker cần thêm tham số use_context_agents:
PATCH_6_FUNC_OLD = """\
def _run_crew_worker(
    topic:        str,
    api_key:      str,
    serper_key:   str,
    model:        str,
    use_manager:  bool,
    ollama_url:   str,           # ✦ truyền thẳng vào worker
    use_mcp:      bool,          # ✦ MCP auto tool
    result_q:     queue.Queue,
    stream_q:     queue.Queue,
    cancel_event: threading.Event,
) -> None:\
"""
PATCH_6_FUNC_NEW = """\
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
) -> None:\
"""

PATCH_6_CREW_OLD = """\
        crew = ResearchCrew(
            api_key=api_key,
            model=model,
            serper_key=serper_key or None,
            stream_queue=stream_q,
            cancel_event=cancel_event,
            use_manager=use_manager,
            use_mcp=use_mcp,
        )\
"""
PATCH_6_CREW_NEW = """\
        crew = ResearchCrew(
            api_key=api_key,
            model=model,
            serper_key=serper_key or None,
            stream_queue=stream_q,
            cancel_event=cancel_event,
            use_manager=use_manager,
            use_mcp=use_mcp,
            use_context_agents=use_context_agents,   # ✦ dynamic specialists
        )\
"""

# ══════════════════════════════════════════════════════════════
# [7] THÊM tham số khi gọi threading.Thread
# ══════════════════════════════════════════════════════════════
# TÌM (khoảng dòng 900):
#             args=(
#                 topic.strip(),
#                 api_key_input,
#                 serper_key_input,
#                 model_choice,
#                 _use_mgr,
#                 _ollama_url,
#                 _use_mcp,
#                 result_q,
#                 stream_q,
#                 cancel_ev,
#             ),
#
# THÊM _use_ctx vào:
PATCH_7_OLD = """\
            args=(
                topic.strip(),
                api_key_input,
                serper_key_input,
                model_choice,
                _use_mgr,
                _ollama_url,        # ✦ truyền vào worker
                _use_mcp,           # ✦ MCP auto tool
                result_q,
                stream_q,
                cancel_ev,
            ),\
"""
PATCH_7_NEW = """\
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
            ),\
"""

# Và cần thêm dòng _use_ctx= trước khi tạo thread:
PATCH_7_VAR_OLD = "        _use_mcp   = st.session_state.get(\"use_mcp\", True)"
PATCH_7_VAR_NEW = """\
        _use_mcp   = st.session_state.get("use_mcp", True)
        _use_ctx   = st.session_state.get("use_context_agents", True)  # ✦\
"""

print("""
╔══════════════════════════════════════════════════════════╗
║  app_patch.py — Đây là FILE HƯỚNG DẪN, không chạy trực tiếp  ║
║  Chạy python apply_patch.py để tự động patch app.py     ║
╚══════════════════════════════════════════════════════════╝

Các patch cần thực hiện:
  [1] Đổi import ResearchCrew → ExtendedResearchCrew
  [2] Thêm session state cho context agents
  [3] Thêm sidebar toggle + preview
  [4] Thêm stream event handler
  [5] Reset specialist_info khi run
  [6] Thêm tham số use_context_agents vào worker function
  [7] Truyền _use_ctx vào thread args
""")
