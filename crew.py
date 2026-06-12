"""
crew.py — ResearchCrew v4  (crewai >= 1.0)
════════════════════════════════════════════════════════════════════
Nâng cấp v4 so với v3.1:
  ✦ Manager Agent  — thêm chế độ Process.hierarchical với một
                     Giám Đốc Nghiên Cứu điều phối toàn bộ crew.
                     Toggle qua tham số `use_manager=True/False`.
  ✦ Hai chế độ:
      Sequential   — Researcher → Analyst → Writer (giống v3)
      Hierarchical — Manager giám sát, giao việc, có thể yêu cầu
                     làm lại nếu output chưa đạt tiêu chuẩn.
  ✦ Manager events — push "agent_active: manager" vào stream_queue
                     để UI hiển thị card Giám Đốc đang hoạt động.
════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import io
import logging
import os
import queue as q_mod
import re
import sys
import threading
import time
import yaml
from datetime import datetime
from pathlib import Path

from crewai import Agent, Task, Crew, Process, LLM
from litellm.exceptions import RateLimitError, NotFoundError

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Custom exception
# ─────────────────────────────────────────────────────────────────

class CrewCancelledException(RuntimeError):
    pass


# ─────────────────────────────────────────────────────────────────
# Provider / Model registry
# ─────────────────────────────────────────────────────────────────

PROVIDER_MODELS: dict[str, list[str]] = {
    "gemini": [
        "gemini/gemini-2.0-flash",
        "gemini/gemini-2.0-flash-exp",
        "gemini/gemini-1.5-pro",
        "gemini/gemini-1.5-flash",
    ],
    "openai": [
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "openai/gpt-4-turbo",
    ],
    "anthropic": [
        "anthropic/claude-3-5-sonnet-20241022",
        "anthropic/claude-3-haiku-20240307",
        "anthropic/claude-3-opus-20240229",
    ],
    "ollama": [
        # ── Khuyến nghị cho Manager Agent (tool calling tốt) ──────
        "ollama_chat/qwen2.5:7b",        # ★ Tốt nhất cho Manager (~4.7 GB)
        "ollama_chat/mistral-nemo",       # ★ Ổn định cho Manager (~7.1 GB)
        "ollama_chat/llama3.1",           # ★ Chấp nhận được cho Manager (~4.7 GB)
        # ── General purpose ───────────────────────────────────────
        "ollama_chat/llama3.2",
        "ollama_chat/llama3.2:1b",
        "ollama_chat/llama3",
        "ollama_chat/mistral",
        "ollama_chat/gemma2",
        "ollama_chat/gemma2:2b",
        "ollama_chat/qwen2.5",
        "ollama_chat/deepseek-r1:8b",
        "ollama_chat/llama3:70b",
    ],
}

MAX_RETRIES = 3
BASE_DELAY  = 30


# ─────────────────────────────────────────────────────────────────
# _ThreadAwareWriter — thread-safe stdout → queue intercept
# ─────────────────────────────────────────────────────────────────

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

class _ThreadAwareWriter(io.TextIOBase):
    """
    Redirect sys.stdout: ghi của worker thread → stream_queue,
    ghi của thread khác → original stdout (không bị ảnh hưởng).
    """

    def __init__(self, stream_queue: q_mod.Queue, original: object, worker_id: int):
        super().__init__()
        self._q         = stream_queue
        self.original   = original
        self._worker_id = worker_id
        self._buf       = ""

    @staticmethod
    def _clean(text: str) -> str:
        return _ANSI_RE.sub("", text)

    def write(self, text: str) -> int:
        if threading.get_ident() == self._worker_id:
            self._buf += text
            if "\n" in self._buf:
                lines = self._buf.split("\n")
                for line in lines[:-1]:
                    clean = self._clean(line).strip()
                    if clean:
                        try:
                            self._q.put_nowait(("verbose", clean))
                        except q_mod.Full:
                            pass
                self._buf = lines[-1]
        else:
            try:
                self.original.write(text)
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        if threading.get_ident() != self._worker_id:
            try:
                self.original.flush()
            except Exception:
                pass

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.original, "errors", "replace")


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _load_yaml(filename: str) -> dict:
    config_dir = Path(__file__).parent / "config"
    with open(config_dir / filename, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def provider_of(model: str) -> str:
    prefix = model.split("/")[0].lower()
    # ollama_chat/ và ollama/ đều là provider "ollama"
    return "ollama" if prefix.startswith("ollama") else prefix


# ── Agent name map để nhận dạng khi Manager giao việc ─────────
_AGENT_ROLE_MAP: dict[str, str] = {
    "researcher": "researcher",
    "research":   "researcher",
    "analyst":    "analyst",
    "analysis":   "analyst",
    "writer":     "writer",
    "writing":    "writer",
    "report":     "writer",
}

def _parse_delegation(tool_input: str) -> tuple[str | None, str | None, str | None]:
    """
    Parse tool_input của "Delegate work to coworker".
    Trả về (coworker_key, task_summary, context_summary).
    tool_input có thể là dict hoặc string JSON.
    """
    import json, re as _re
    try:
        if isinstance(tool_input, dict):
            data = tool_input
        else:
            data = json.loads(str(tool_input))
        coworker = str(data.get("coworker", "")).lower().strip()
        task_txt = str(data.get("task", ""))[:200]
        ctx_txt  = str(data.get("context", ""))[:150]
        # map coworker string → agent key
        agent_key = None
        for kw, key in _AGENT_ROLE_MAP.items():
            if kw in coworker:
                agent_key = key
                break
        return agent_key, task_txt, ctx_txt
    except Exception:
        # Fallback: scan raw string
        raw = str(tool_input).lower()
        for kw, key in _AGENT_ROLE_MAP.items():
            if kw in raw:
                return key, str(tool_input)[:200], ""
        return None, str(tool_input)[:200], ""


def _format_step(step) -> str:
    """AgentAction | AgentFinish → chuỗi log, với delegation parsing đặc biệt."""
    try:
        tool = getattr(step, "tool", "") or ""
        tool_input = getattr(step, "tool_input", "") or ""

        # ── Delegation event ─────────────────────────────────────
        if "delegate" in tool.lower():
            agent_key, task_txt, ctx_txt = _parse_delegation(tool_input)
            agent_label = {
                "researcher": "🔍 Researcher",
                "analyst":    "📊 Analyst",
                "writer":     "✍️ Writer",
            }.get(agent_key or "", f"❓ {agent_key or 'unknown'}")
            reason = task_txt[:180] if task_txt else "(không rõ lý do)"
            context_hint = f" | Context: {ctx_txt[:80]}" if ctx_txt else ""
            # Đặc biệt: trả về tuple marker để stream handler bắt
            return f"__DELEGATE__{agent_key or 'unknown'}||{agent_label}||{reason}{context_hint}"

        # ── AgentFinish ──────────────────────────────────────────
        if hasattr(step, "output"):
            out    = str(step.output)[:300]
            thought = getattr(step, "thought", "")
            return f"✅ {('Thought: ' + thought[:100] + ' | ') if thought else ''}Output: {out}"

        # ── AgentAction thông thường ─────────────────────────────
        parts = []
        thought = getattr(step, "thought", "")
        if thought:
            parts.append(f"Thought: {str(thought)[:150]}")
        if tool and "delegate" not in tool.lower():
            parts.append(f"Tool: {tool}")
        result = getattr(step, "result", "")
        if result:
            parts.append(f"Result: {str(result)[:150]}")
        return " | ".join(parts) if parts else str(step)[:300]
    except Exception:
        return str(step)[:300]


# ─────────────────────────────────────────────────────────────────
# MCP Tool Manager integration
# ─────────────────────────────────────────────────────────────────

def build_search_tools(
    serper_key: str | None = None,
    topic: str = "",
    llm=None,
    stream_queue: "q_mod.Queue | None" = None,
    use_mcp: bool = True,
) -> list:
    """
    Phiên bản nâng cấp: dùng MCPToolManager để tự động quyết định
    và tải tool phù hợp với topic.

    Args:
        serper_key:   Serper API key (nếu có).
        topic:        Chủ đề nghiên cứu — MCPToolManager dùng để phân tích.
        llm:          LLM instance để quyết định tool (nếu None → dùng heuristic).
        stream_queue: Queue để push tiến trình về UI.
        use_mcp:      Bật/tắt MCP auto-decision (False = fallback sang Serper/DDG thủ công).
    """
    if use_mcp and topic:
        try:
            from mcp_tool_manager import MCPToolManager
            mgr = MCPToolManager(
                stream_queue=stream_queue,
                llm=llm,
                use_llm_decision=(llm is not None),
            )
            tools = mgr.resolve_tools(topic, serper_key=serper_key)
            if tools:
                logger.info(f"[MCP] Tools resolved: {mgr.tool_names}")
                return tools
        except Exception as e:
            logger.warning(f"[MCP] MCPToolManager error: {e} — fallback sang legacy")

    # ── Legacy fallback (không có topic hoặc MCP tắt) ──────────
    if serper_key and serper_key.strip():
        try:
            from crewai_tools import SerperDevTool
            os.environ["SERPER_API_KEY"] = serper_key.strip()
            logger.info("[Tools] SerperDevTool ✓ (legacy)")
            return [SerperDevTool()]
        except ImportError:
            pass

    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        from crewai.tools import BaseTool
        _ddg = DuckDuckGoSearchRun()

        class _DDGTool(BaseTool):
            name: str        = "web_search_duckduckgo"
            description: str = (
                "Tìm kiếm thông tin trên web qua DuckDuckGo. "
                "Input: câu truy vấn. Dùng tiếng Anh + năm hiện tại để có kết quả mới nhất."
            )
            def _run(self, query: str) -> str:
                try:
                    return _ddg.run(query)
                except Exception as exc:
                    return f"Lỗi tìm kiếm: {exc}"

        logger.info("[Tools] DuckDuckGoSearchRun ✓ (legacy)")
        return [_DDGTool()]
    except ImportError:
        logger.warning("[Tools] Không có search tool nào.")
        return []


# ─────────────────────────────────────────────────────────────────
# ResearchCrew  ✦ v4: thêm use_manager option
# ─────────────────────────────────────────────────────────────────

class ResearchCrew:
    def __init__(
        self,
        api_key:      str,
        model:        str = "gemini/gemini-2.0-flash",
        serper_key:   str | None = None,
        stream_queue: q_mod.Queue | None = None,
        cancel_event: threading.Event | None = None,
        use_manager:  bool = False,            # ✦ bật/tắt Manager Agent
        use_mcp:      bool = True,             # ✦ MCP auto tool decision
    ):
        self.api_key      = api_key
        self.model        = model
        self.active_model = model
        self.serper_key   = serper_key
        self.stream_queue = stream_queue
        self.cancel_event = cancel_event or threading.Event()
        self.use_manager  = use_manager
        self.topic        = ""                 # ✦ MCP — set trong run()
        self.use_mcp      = use_mcp            # ✦ MCP
        self.llm          = self._build_llm()
        self._agents_cfg  = _load_yaml("agents.yaml")
        self._tasks_cfg   = _load_yaml("tasks.yaml")
        self.search_tools = build_search_tools(serper_key)

    @staticmethod
    def _preflight_ollama(base: str) -> None:
        """
        Kiểm tra Ollama có đang chạy không TRƯỚC khi khởi tạo crew.
        Ném RuntimeError với hướng dẫn cụ thể nếu không kết nối được.
        """
        import urllib.request
        import urllib.error
        try:
            req = urllib.request.Request(f"{base}/api/tags")
            with urllib.request.urlopen(req, timeout=4):
                pass
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"❌ Không kết nối được Ollama tại: {base}\n\n"
                f"Nguyên nhân: {e.reason}\n\n"
                "Hướng dẫn:\n"
                "  1. Mở terminal và chạy: ollama serve\n"
                "  2. Kiểm tra port: ollama serve mặc định dùng port 11434\n"
                "  3. Nếu dùng port khác, sửa 'Ollama Base URL' ở sidebar\n"
                "  4. Pull model nếu chưa có: ollama pull llama3.2"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"❌ Lỗi kết nối Ollama ({base}): {e}\n"
                "Chạy 'ollama serve' trong terminal và thử lại."
            ) from e

    def _build_llm(self, model: str | None = None, for_manager: bool = False) -> LLM:
        m    = model or self.active_model
        prov = provider_of(m)
        # Manager cần temperature thấp để JSON tool call chính xác
        temp = 0.1 if (for_manager and prov == "ollama") else 0.7
        kw: dict = dict(model=m, temperature=temp)
        if prov == "gemini":
            kw["api_key"] = self.api_key
        elif prov == "openai":
            os.environ["OPENAI_API_KEY"] = self.api_key
        elif prov == "anthropic":
            os.environ["ANTHROPIC_API_KEY"] = self.api_key
        elif prov == "ollama":
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

            # ── Kiểm tra Ollama trước khi làm gì khác ─────────────
            self._preflight_ollama(base)

            # ── Patch LiteLLM trực tiếp (quan trọng nhất) ─────────
            try:
                import litellm as _litellm
                _litellm.api_base = base
                _litellm.OLLAMA_API_BASE = base
                os.environ["OLLAMA_API_BASE"] = base
                os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
            except Exception:
                pass

            # ── Truyền cả hai tên param vì các version dùng tên khác nhau ──
            kw["api_base"] = base    # litellm < 1.35
            kw["base_url"] = base    # litellm >= 1.35 / crewai >= 0.80

            # ── Ollama-specific params để tránh None/empty response ──
            # LƯU Ý: num_ctx/num_predict KHÔNG được truyền flat vào LLM()
            # vì CrewAI dùng OpenAI-compatible client sẽ reject.
            # Phải truyền qua OLLAMA_NUM_CTX env var — cách duy nhất hoạt động
            # ổn định trên mọi version crewai/litellm.
            if for_manager:
                os.environ["OLLAMA_NUM_CTX"]     = "8192"  # context lớn cho Manager
                os.environ["OLLAMA_NUM_PREDICT"] = "1024"  # giới hạn output Manager
            else:
                os.environ["OLLAMA_NUM_CTX"]     = "4096"
                os.environ["OLLAMA_NUM_PREDICT"] = "2048"

            # ── Dummy OpenAI key để LiteLLM không fallback về OpenAI ──
            if not os.environ.get("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = "ollama-local-no-key-needed"

        return LLM(**kw)

    def _push(self, msg_type: str, content: str) -> None:
        if self.stream_queue:
            try:
                self.stream_queue.put_nowait((msg_type, content))
            except q_mod.Full:
                pass

    def _make_step_callback(self):
        def _cb(step):
            if self.cancel_event.is_set():
                raise CrewCancelledException("Đã hủy.")
            try:
                msg = _format_step(step)
                if not msg.strip():
                    return
                # ── Delegation event: push riêng để UI xử lý ─────
                if msg.startswith("__DELEGATE__"):
                    # format: __DELEGATE__<agent_key>||<label>||<reason>
                    payload = msg[len("__DELEGATE__"):]
                    parts   = payload.split("||", 2)
                    agent_key   = parts[0] if len(parts) > 0 else "unknown"
                    agent_label = parts[1] if len(parts) > 1 else agent_key
                    reason      = parts[2] if len(parts) > 2 else ""
                    self._push("manager_delegate", f"{agent_key}|||{agent_label}|||{reason}")
                    # cũng push agent_active để UI đổi card trạng thái
                    self._push("agent_active", agent_key)
                else:
                    self._push("step", msg)
            except CrewCancelledException:
                raise
            except Exception:
                pass
        return _cb

    def _make_task_callback(self, agent_name: str, next_agent: str | None):
        def _cb(task_output):
            if self.cancel_event.is_set():
                return
            preview = str(task_output)[:250].replace("\n", " ")
            self._push("task_done", f"{agent_name}|||{preview}")
            if next_agent:
                self._push("agent_active", next_agent)
        return _cb

    # ── Date-aware fill ────────────────────────────────────────
    def _fill(self, text: str, topic: str) -> str:
        now = datetime.now()
        return (
            text
            .replace("{topic}",        topic)
            .replace("{current_date}", now.strftime("%d/%m/%Y"))
            .replace("{current_year}", str(now.year))
            .replace("{current_month}", now.strftime("%m/%Y"))
        )

    # ── ✦ Build Manager Agent ──────────────────────────────────
    def _build_manager_agent(self, topic: str) -> Agent:
        """
        Tạo Manager Agent — điều phối toàn bộ crew trong chế độ
        Process.hierarchical. Agent này KHÔNG có trong danh sách
        agents của Crew mà được truyền qua manager_agent=...
        Dùng LLM riêng với temperature thấp + context lớn hơn cho Ollama.
        """
        f = lambda t: self._fill(t, topic)
        _LANG_RULE = (
            "\n\n🔴 QUY TẮC NGÔN NGỮ BẮT BUỘC: "
            "Bạn PHẢI giao tiếp và viết toàn bộ output bằng TIẾNG VIỆT. "
            "TUYỆT ĐỐI không dùng tiếng Trung (Chinese) hay tiếng Anh trong nội dung chính."
        )
        manager_llm = self._build_llm(for_manager=True)
        return Agent(
            role=f(self._agents_cfg["manager"]["role"]),
            goal=f(self._agents_cfg["manager"]["goal"]) + _LANG_RULE,
            backstory=f(self._agents_cfg["manager"]["backstory"]) + _LANG_RULE,
            llm=manager_llm,
            verbose=True,
            allow_delegation=True,   # Manager PHẢI có quyền giao việc
            max_iter=5,              # tránh Manager loop vô tận khi Ollama chậm
        )

    # ── Build Crew (sequential hoặc hierarchical) ──────────────
    def _build_crew(self, topic: str):
        f = lambda t: self._fill(t, topic)

        # ── Instruction ngôn ngữ bắt buộc — chèn vào mọi Agent ──
        _LANG_RULE = (
            "\n\n🔴 QUY TẮC NGÔN NGỮ BẮT BUỘC: "
            "Bạn PHẢI trả lời và viết toàn bộ output bằng TIẾNG VIỆT. "
            "TUYỆT ĐỐI không dùng tiếng Trung (Chinese), không dùng tiếng Anh "
            "trong phần nội dung chính. Đây là yêu cầu không thể bỏ qua."
        )

        # ── Worker agents ────────────────────────────────────
        researcher = Agent(
            role=self._agents_cfg["researcher"]["role"],
            goal=f(self._agents_cfg["researcher"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["researcher"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=self.search_tools,
            verbose=True,
            allow_delegation=False,
        )
        analyst = Agent(
            role=self._agents_cfg["analyst"]["role"],
            goal=f(self._agents_cfg["analyst"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["analyst"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=[],
            verbose=True,
            allow_delegation=False,
        )
        writer = Agent(
            role=self._agents_cfg["writer"]["role"],
            goal=f(self._agents_cfg["writer"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["writer"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=[],
            verbose=True,
            allow_delegation=False,
        )

        # ── Tasks ─────────────────────────────────────────────
        # Trong hierarchical mode, vẫn giữ agent= để làm "gợi ý"
        # cho Manager — Manager sẽ là người quyết định cuối cùng.
        rt = Task(
            description=f(self._tasks_cfg["research_task"]["description"]),
            expected_output=self._tasks_cfg["research_task"]["expected_output"],
            agent=researcher,
            callback=self._make_task_callback(
                "researcher",
                None if self.use_manager else "analyst",
                # hierarchical: Manager tự quyết định next step, không push signal dư
            ),
        )
        at = Task(
            description=f(self._tasks_cfg["analysis_task"]["description"]),
            expected_output=self._tasks_cfg["analysis_task"]["expected_output"],
            agent=analyst, context=[rt],
            callback=self._make_task_callback(
                "analyst",
                None if self.use_manager else "writer",
            ),
        )
        wt = Task(
            description=f(self._tasks_cfg["writing_task"]["description"]),
            expected_output=self._tasks_cfg["writing_task"]["expected_output"],
            agent=writer, context=[rt, at],
            callback=self._make_task_callback("writer", None),
        )

        # ── ✦ Chọn Process ─────────────────────────────────────
        if self.use_manager:
            manager = self._build_manager_agent(topic)
            self._push("manager_mode", "hierarchical")
            crew = Crew(
                agents=[researcher, analyst, writer],
                tasks=[rt, at, wt],
                process=Process.hierarchical,
                manager_agent=manager,         # ✦ Manager tùy chỉnh
                verbose=True,
                step_callback=self._make_step_callback(),
            )
        else:
            crew = Crew(
                agents=[researcher, analyst, writer],
                tasks=[rt, at, wt],
                process=Process.sequential,
                verbose=True,
                step_callback=self._make_step_callback(),
            )

        return crew, rt, at, wt

    def _kickoff_with_retry(self, topic: str):
        prov          = provider_of(self.model)
        fallback      = PROVIDER_MODELS.get(prov, [self.model])
        models_to_try = [self.model] + [m for m in fallback if m != self.model]
        last_error    = None

        for model in models_to_try:
            self.active_model = model
            self.llm          = self._build_llm(model)
            self._push("model_change", model)

            for attempt in range(1, MAX_RETRIES + 1):
                if self.cancel_event.is_set():
                    raise CrewCancelledException("Đã hủy.")
                try:
                    crew, rt, at, wt = self._build_crew(topic)

                    # ✦ Push agent đầu tiên active
                    if self.use_manager:
                        self._push("agent_active", "manager")
                    else:
                        self._push("agent_active", "researcher")

                    output = crew.kickoff()
                    return output, rt, at, wt

                except CrewCancelledException:
                    raise
                except NotFoundError as e:
                    last_error = e
                    self._push("warning", f"Model không tồn tại: {model} → thử tiếp...")
                    break
                except RateLimitError as e:
                    last_error = e
                    wait = min(BASE_DELAY * (2 ** (attempt - 1)), 300)
                    self._push("warning", f"Rate limit | {model} | lần {attempt}/{MAX_RETRIES} | chờ {wait}s...")
                    if attempt < MAX_RETRIES:
                        deadline = time.time() + wait
                        while time.time() < deadline:
                            if self.cancel_event.is_set():
                                raise CrewCancelledException("Đã hủy trong khi chờ.")
                            time.sleep(2)
                    else:
                        self._push("warning", f"Hết retry cho {model} → thử model khác...")
                except Exception as e:
                    err_str = str(e).lower()
                    # "None or empty" = Ollama timeout/context overflow → retry
                    if "none or empty" in err_str or "invalid response" in err_str:
                        last_error = e
                        wait = 5 * attempt
                        self._push("warning",
                            f"⚠ Ollama trả về rỗng (lần {attempt}/{MAX_RETRIES}) — "
                            f"có thể do context overflow hoặc model quá tải. "
                            f"Thử lại sau {wait}s... "
                            f"(Gợi ý: dùng qwen2.5:7b hoặc mistral-nemo)"
                        )
                        if attempt < MAX_RETRIES:
                            deadline = time.time() + wait
                            while time.time() < deadline:
                                if self.cancel_event.is_set():
                                    raise CrewCancelledException("Đã hủy.")
                                time.sleep(1)
                        else:
                            self._push("warning", f"Hết retry cho {model} → thử model khác...")
                            break
                    else:
                        logger.error(f"[Crew] {e}")
                        raise

        raise RuntimeError(f"Tất cả models thất bại.\nLỗi cuối: {last_error}")

    def run(self, topic: str) -> dict:
        # ✦ MCP: reinit tools với topic thực tế (vì __init__ chưa có topic)
        self.topic        = topic
        self.search_tools = build_search_tools(
            serper_key=self.serper_key,
            topic=topic,
            llm=self.llm,
            stream_queue=self.stream_queue,
            use_mcp=self.use_mcp,
        )
        output, rt, at, wt = self._kickoff_with_retry(topic)
        return {
            "research":    str(rt.output.raw) if rt.output else "",
            "analysis":    str(at.output.raw) if at.output else "",
            "report":      str(wt.output.raw) if wt.output else "",
            "final":       str(output),
            "used_search": bool(self.search_tools),
            "model":       self.active_model,
            "use_manager": self.use_manager,   # ✦ lưu vào history
            "mcp_tools":   [getattr(t, "name", type(t).__name__) for t in self.search_tools],
        }
