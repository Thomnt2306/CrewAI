"""
apply_patch.py — Tự động patch app.py để tích hợp Context-Aware Dynamic Agents.
Chạy: python apply_patch.py
"""

import shutil
from pathlib import Path

APP = Path(__file__).parent / "app.py"
BAK = APP.with_suffix(".py.bak_v4")


def patch(content: str, old: str, new: str, label: str) -> str:
    if old not in content:
        print(f"  ⚠️  [{label}] Không tìm thấy đoạn cần patch — bỏ qua")
        return content
    result = content.replace(old, new, 1)
    print(f"  ✅  [{label}] Patch thành công")
    return result


def main():
    print(f"\n🔧 Patching {APP.name} ...\n")

    # Backup
    shutil.copy(APP, BAK)
    print(f"  💾  Backup → {BAK.name}\n")

    content = APP.read_text(encoding="utf-8")

    # ── [1] Import ───────────────────────────────────────────────
    content = patch(
        content,
        old="from crew     import ResearchCrew, CrewCancelledException, PROVIDER_MODELS",
        new=(
            "from crew          import CrewCancelledException, PROVIDER_MODELS\n"
            "from crew_extended import ExtendedResearchCrew as ResearchCrew, preview_context"
        ),
        label="1/7 Import",
    )

    # ── [2] Session state default ────────────────────────────────
    content = patch(
        content,
        old='"use_mcp":            True,   # ✦ MCP auto tool decision',
        new=(
            '"use_mcp":            True,   # ✦ MCP auto tool decision\n'
            '    "use_context_agents": True,    # ✦ Context-Aware Dynamic Agents\n'
            '    "specialist_info":    None,    # ✦ info về specialist đã spawn'
        ),
        label="2/7 Session state",
    )

    # ── [3] Toggle + preview ────────────────────────────────────
    content = patch(
        content,
        old="    st.session_state.use_mcp = use_mcp_toggle",
        new="""    st.session_state.use_mcp = use_mcp_toggle

    st.markdown("---")

    # ── ✦ Context-Aware Dynamic Agents ──────────────────────────
    st.markdown("**🧠 Context-Aware Specialist**")
    use_ctx_toggle = st.toggle(
        "🎯 Tự động thêm Specialist theo topic",
        value=st.session_state.get("use_context_agents", True),
        disabled=st.session_state.is_running,
        help=(
            "Bật: Phân tích topic → tự thêm Agent chuyên biệt phù hợp\\n"
            "(Tech / Finance / Healthcare / Climate / Geopolitics / ...)\\n"
            "Tắt: Chỉ dùng pipeline cơ bản Researcher → Analyst → Writer."
        ),
    )
    st.session_state.use_context_agents = use_ctx_toggle

    # Preview specialist sẽ được dùng
    _topic_preview = st.session_state.get("current_topic", "") or topic.strip()
    if use_ctx_toggle and _topic_preview and not st.session_state.is_running:
        try:
            _pv = preview_context(_topic_preview)
            _conf_pct   = int(_pv["confidence"] * 100)
            _conf_color = "#4ade80" if _conf_pct >= 50 else "#fbbf24" if _conf_pct >= 25 else "#6b7280"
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
            pass""",
        label="3/7 Sidebar toggle",
    )

    # ── [4] Stream event handler ────────────────────────────────
    old_mcp_handler = (
        '                    elif msg_type == "mcp_ready":\n'
        '                        # Lưu tên tools đã được MCP chọn để hiển thị sidebar\n'
        '                        st.session_state["mcp_ready_tools"] = content'
    )
    new_mcp_handler = (
        '                    elif msg_type == "mcp_ready":\n'
        '                        # Lưu tên tools đã được MCP chọn để hiển thị sidebar\n'
        '                        st.session_state["mcp_ready_tools"] = content\n'
        '                    elif msg_type in ("specialist_spawned", "context_profile_preview"):\n'
        '                        # Specialist agent info\n'
        '                        segs = content.split("|||", 2)\n'
        '                        domain     = segs[0].strip() if len(segs) > 0 else ""\n'
        '                        label      = segs[1].strip() if len(segs) > 1 else "Specialist"\n'
        '                        confidence = segs[2].strip() if len(segs) > 2 else ""\n'
        '                        spawned    = (msg_type == "specialist_spawned")\n'
        '                        st.session_state["specialist_info"] = {\n'
        '                            "domain": domain, "label": label,\n'
        '                            "confidence": confidence, "spawned": spawned,\n'
        '                        }\n'
        '                        if spawned and domain not in st.session_state.agent_states:\n'
        '                            st.session_state.agent_states[domain] = "idle"'
    )
    content = patch(content, old_mcp_handler, new_mcp_handler, label="4/7 Stream handler")

    # ── [5] Reset specialist_info khi run ──────────────────────
    content = patch(
        content,
        old='        st.session_state["mcp_ready_tools"] = ""  # ✦ reset MCP tools display',
        new=(
            '        st.session_state["mcp_ready_tools"] = ""  # ✦ reset MCP tools display\n'
            '        st.session_state["specialist_info"] = None   # ✦ reset specialist info'
        ),
        label="5/7 Reset on run",
    )

    # ── [6] Worker function signature ──────────────────────────
    content = patch(
        content,
        old=(
            "def _run_crew_worker(\n"
            "    topic:        str,\n"
            "    api_key:      str,\n"
            "    serper_key:   str,\n"
            "    model:        str,\n"
            "    use_manager:  bool,\n"
            "    ollama_url:   str,           # ✦ truyền thẳng vào worker\n"
            "    use_mcp:      bool,          # ✦ MCP auto tool\n"
            "    result_q:     queue.Queue,\n"
            "    stream_q:     queue.Queue,\n"
            "    cancel_event: threading.Event,\n"
            ") -> None:"
        ),
        new=(
            "def _run_crew_worker(\n"
            "    topic:              str,\n"
            "    api_key:            str,\n"
            "    serper_key:         str,\n"
            "    model:              str,\n"
            "    use_manager:        bool,\n"
            "    ollama_url:         str,\n"
            "    use_mcp:            bool,\n"
            "    use_context_agents: bool,     # ✦ Context-Aware Dynamic Agents\n"
            "    result_q:           queue.Queue,\n"
            "    stream_q:           queue.Queue,\n"
            "    cancel_event:       threading.Event,\n"
            ") -> None:"
        ),
        label="6a/7 Worker signature",
    )
    content = patch(
        content,
        old=(
            "        crew = ResearchCrew(\n"
            "            api_key=api_key,\n"
            "            model=model,\n"
            "            serper_key=serper_key or None,\n"
            "            stream_queue=stream_q,\n"
            "            cancel_event=cancel_event,\n"
            "            use_manager=use_manager,\n"
            "            use_mcp=use_mcp,\n"
            "        )"
        ),
        new=(
            "        crew = ResearchCrew(\n"
            "            api_key=api_key,\n"
            "            model=model,\n"
            "            serper_key=serper_key or None,\n"
            "            stream_queue=stream_q,\n"
            "            cancel_event=cancel_event,\n"
            "            use_manager=use_manager,\n"
            "            use_mcp=use_mcp,\n"
            "            use_context_agents=use_context_agents,  # ✦ dynamic specialists\n"
            "        )"
        ),
        label="6b/7 Crew constructor",
    )

    # ── [7] Thread args ─────────────────────────────────────────
    content = patch(
        content,
        old='        _use_mcp   = st.session_state.get("use_mcp", True)',
        new=(
            '        _use_mcp   = st.session_state.get("use_mcp", True)\n'
            '        _use_ctx   = st.session_state.get("use_context_agents", True)  # ✦'
        ),
        label="7a/7 _use_ctx variable",
    )
    content = patch(
        content,
        old=(
            "            args=(\n"
            "                topic.strip(),\n"
            "                api_key_input,\n"
            "                serper_key_input,\n"
            "                model_choice,\n"
            "                _use_mgr,\n"
            "                _ollama_url,        # ✦ truyền vào worker\n"
            "                _use_mcp,           # ✦ MCP auto tool\n"
            "                result_q,\n"
            "                stream_q,\n"
            "                cancel_ev,\n"
            "            ),"
        ),
        new=(
            "            args=(\n"
            "                topic.strip(),\n"
            "                api_key_input,\n"
            "                serper_key_input,\n"
            "                model_choice,\n"
            "                _use_mgr,\n"
            "                _ollama_url,\n"
            "                _use_mcp,\n"
            "                _use_ctx,           # ✦ Context-Aware Dynamic Agents\n"
            "                result_q,\n"
            "                stream_q,\n"
            "                cancel_ev,\n"
            "            ),"
        ),
        label="7b/7 Thread args",
    )

    APP.write_text(content, encoding="utf-8")
    print(f"\n✅ Patch hoàn tất! File đã được cập nhật: {APP.name}")
    print(f"   Backup giữ tại: {BAK.name}")
    print("\nKiểm tra nhanh:")
    print("  python -c \"import ast, pathlib; ast.parse(pathlib.Path('app.py').read_text()); print('✅ Syntax OK')\"")


if __name__ == "__main__":
    main()
