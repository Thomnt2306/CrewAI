"""
crew_extended.py — ResearchCrew v5: Context-Aware Dynamic Agents
════════════════════════════════════════════════════════════════════
Kế thừa ResearchCrew (crew.py) và override _build_crew() để:
  ✦ Phân tích topic → detect domain (technology / finance / healthcare / ...)
  ✦ Tự động inject Specialist Agent phù hợp vào pipeline
  ✦ Sequential: Researcher → Analyst → [Specialist] → Writer
  ✦ Hierarchical: Manager điều phối + Specialist tham gia

KHÔNG sửa crew.py gốc — chỉ import và extend.

Cách dùng trong app.py:
─────────────────────────
    # Thay:
    from crew import ResearchCrew
    # Bằng:
    from crew_extended import ExtendedResearchCrew as ResearchCrew
════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import logging
import queue as q_mod
import threading
from typing import TYPE_CHECKING

from crewai import Agent, Task, Crew, Process

# Import crew gốc
from crew import ResearchCrew, _load_yaml, PROVIDER_MODELS, CrewCancelledException
from context_agent_factory import ContextAgentFactory, ContextProfile

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Language enforcement string (dùng chung)
# ─────────────────────────────────────────────────────────────────

_LANG_RULE = (
    "\n\n🔴 QUY TẮC NGÔN NGỮ BẮT BUỘC: "
    "Bạn PHẢI trả lời và viết toàn bộ output bằng TIẾNG VIỆT. "
    "TUYỆT ĐỐI không dùng tiếng Trung (Chinese), không dùng tiếng Anh "
    "trong phần nội dung chính. Đây là yêu cầu không thể bỏ qua."
)

# Nhãn domain để hiển thị trên UI
_DOMAIN_LABELS: dict[str, str] = {
    "technology":    "⚙️ Tech Specialist",
    "finance":       "💹 Financial Risk Analyst",
    "healthcare":    "🏥 Medical Evidence Reviewer",
    "environment":   "🌿 Climate Policy Analyst",
    "politics":      "🌐 Geopolitical Analyst",
    "business":      "📈 Market Strategy Analyst",
    "science":       "🔬 Scientific Literature Reviewer",
    "education":     "📚 Education Policy Analyst",
    "culture":       "🎨 Cultural Analyst",
    "legal":         "⚖️ Legal Compliance Analyst",
    "general":       "🧠 Domain Expert",
}


class ExtendedResearchCrew(ResearchCrew):
    """
    ResearchCrew v5 — thêm Context-Aware Dynamic Agents.

    Tham số mới:
        use_context_agents (bool): Bật/tắt tính năng dynamic agents.
                                   Default: True.
        max_dynamic_agents (int):  Số specialist agent tối đa mỗi run.
                                   Default: 1 (khuyến nghị để tiết kiệm token).
    """

    def __init__(
        self,
        *args,
        use_context_agents: bool = True,
        max_dynamic_agents: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_context_agents = use_context_agents
        self.max_dynamic_agents = max_dynamic_agents
        self._context_profile: ContextProfile | None = None
        self._dynamic_agents: list = []

        # Factory khởi tạo ngay, llm sẽ được update trong run()
        self._factory = ContextAgentFactory(
            llm=self.llm,
            stream_queue=self.stream_queue,
            max_agents=self.max_dynamic_agents,
            lang_rule=_LANG_RULE,
        )

    @property
    def context_profile(self) -> ContextProfile | None:
        """Kết quả phân tích topic của lần run gần nhất."""
        return self._context_profile

    @property
    def dynamic_agent_roles(self) -> list[str]:
        """Danh sách role_key của dynamic agents đã spawn."""
        return [da.role_key for da in self._dynamic_agents]

    # ── Override _build_crew ──────────────────────────────────────
    def _build_crew(self, topic: str):
        """
        Override phương thức gốc:
        - Xây dựng base agents/tasks như cũ
        - Nếu use_context_agents=True, inject Specialist Agent
        - Trả về (crew, rt, at, wt) như interface gốc để _kickoff_with_retry hoạt động
        """
        f = lambda t: self._fill(t, topic)

        # ── Worker agents (giống crew.py gốc) ─────────────────
        researcher = Agent(
            role=self._agents_cfg["researcher"]["role"],
            goal=f(self._agents_cfg["researcher"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["researcher"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=self.search_tools,
            verbose=True, allow_delegation=False,
        )
        analyst = Agent(
            role=self._agents_cfg["analyst"]["role"],
            goal=f(self._agents_cfg["analyst"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["analyst"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=[],
            verbose=True, allow_delegation=False,
        )
        writer = Agent(
            role=self._agents_cfg["writer"]["role"],
            goal=f(self._agents_cfg["writer"]["goal"]) + _LANG_RULE,
            backstory=self._agents_cfg["writer"]["backstory"] + _LANG_RULE,
            llm=self.llm, tools=[],
            verbose=True, allow_delegation=False,
        )

        # ── Base tasks ─────────────────────────────────────────
        rt = Task(
            description=f(self._tasks_cfg["research_task"]["description"]),
            expected_output=self._tasks_cfg["research_task"]["expected_output"],
            agent=researcher,
            callback=self._make_task_callback(
                "researcher",
                None if self.use_manager else "analyst",
            ),
        )
        at = Task(
            description=f(self._tasks_cfg["analysis_task"]["description"]),
            expected_output=self._tasks_cfg["analysis_task"]["expected_output"],
            agent=analyst, context=[rt],
            # callback sẽ được ghi đè sau khi factory chạy (nếu có dynamic agents)
            callback=self._make_task_callback(
                "analyst",
                None if self.use_manager else "writer",
            ),
        )
        wt = Task(
            description=f(self._tasks_cfg["writing_task"]["description"]),
            expected_output=self._tasks_cfg["writing_task"]["expected_output"],
            agent=writer, context=[rt, at],  # context sẽ được mở rộng sau nếu có specialist
            callback=self._make_task_callback("writer", None),
        )

        # ── Context-Aware Dynamic Agents ───────────────────────
        all_agents  = [researcher, analyst]
        all_tasks   = [rt, at]
        specialist_tasks: list[Task] = []

        if self.use_context_agents:
            # Update llm và stream_queue vào factory (có thể thay đổi giữa các retries)
            self._factory.llm          = self.llm
            self._factory.stream_queue = self.stream_queue

            # Build dynamic agents với context từ [rt, at]
            self._dynamic_agents = self._factory.build(
                topic=topic,
                search_tools=None,        # specialist không cần search tool
                context_tasks=[rt, at],
            )
            self._context_profile = self._factory.last_profile

            if self._dynamic_agents:
                # Thông báo cho UI
                profile = self._context_profile
                domain_label = _DOMAIN_LABELS.get(profile.primary_domain, "🧠 Specialist")
                self._push(
                    "specialist_spawned",
                    f"{profile.primary_domain}|||{domain_label}|||{profile.confidence:.2f}"
                )
                logger.info(
                    f"[ExtendedCrew] Specialist spawned: "
                    f"{[da.role_key for da in self._dynamic_agents]}"
                )

                for i, da in enumerate(self._dynamic_agents):
                    specialist_tasks.append(da.crewai_task)
                    all_agents.append(da.crewai_agent)
                    all_tasks.append(da.crewai_task)

                    # Cập nhật task callback cho analyst (next → specialist)
                    if i == 0 and not self.use_manager:
                        at.callback = self._make_task_callback(
                            "analyst", da.role_key
                        )
                    # Task callback cho specialist (next → writer nếu là last)
                    if not self.use_manager:
                        next_agent = (
                            self._dynamic_agents[i + 1].role_key
                            if i + 1 < len(self._dynamic_agents)
                            else "writer"
                        )
                        da.crewai_task.callback = self._make_task_callback(
                            da.role_key, next_agent if next_agent != "writer" else None
                        )

                # Writing task nhận context từ specialist tasks
                wt = Task(
                    description=f(self._tasks_cfg["writing_task"]["description"]),
                    expected_output=self._tasks_cfg["writing_task"]["expected_output"],
                    agent=writer,
                    context=[rt, at] + specialist_tasks,  # ✦ expanded context
                    callback=self._make_task_callback("writer", None),
                )

        # Thêm writer vào cuối
        all_agents.append(writer)
        all_tasks.append(wt)

        # ── Chọn Process ──────────────────────────────────────
        if self.use_manager:
            manager = self._build_manager_agent(topic)
            self._push("manager_mode", "hierarchical")
            crew = Crew(
                agents=all_agents,
                tasks=all_tasks,
                process=Process.hierarchical,
                manager_agent=manager,
                verbose=True,
                step_callback=self._make_step_callback(),
            )
        else:
            crew = Crew(
                agents=all_agents,
                tasks=all_tasks,
                process=Process.sequential,
                verbose=True,
                step_callback=self._make_step_callback(),
            )

        return crew, rt, at, wt

    # ── Override run() để thêm specialist info vào output ────────
    def run(self, topic: str) -> dict:
        # Phân tích topic trước để có thể push preview ngay
        if self.use_context_agents:
            preview = self._factory.analyze(topic)
            self._context_profile = preview
            domain_label = _DOMAIN_LABELS.get(preview.primary_domain, "🧠 Specialist")
            self._push(
                "context_profile_preview",
                f"{preview.primary_domain}|||{domain_label}|||{preview.confidence:.2f}"
            )

        result = super().run(topic)

        # Bổ sung metadata về dynamic agents vào kết quả
        if self._context_profile:
            result["context_domain"]     = self._context_profile.primary_domain
            result["context_confidence"] = round(self._context_profile.confidence, 2)
            result["dynamic_agents"]     = self.dynamic_agent_roles
        else:
            result["context_domain"]     = None
            result["context_confidence"] = 0.0
            result["dynamic_agents"]     = []

        return result


# ─────────────────────────────────────────────────────────────────
# Tiện ích: preview domain mà không chạy crew
# ─────────────────────────────────────────────────────────────────

def preview_context(topic: str, llm=None) -> dict:
    """
    Phân tích topic và trả về thông tin domain detection.
    Dùng để hiển thị preview trên UI trước khi user bấm Run.

    Parameters
    ----------
    topic : str
        Chủ đề cần phân tích.
    llm : optional
        LLM instance (crewai LLM). Nếu truyền vào sẽ dùng LLMTopicAnalyzer thay
        keyword heuristic → kết quả chính xác hơn, nhưng tốn 1 LLM call.
        Nếu None (mặc định), fallback về keyword scoring (nhanh, không tốn token).

    Returns:
        {
            "primary_domain": str,
            "domain_label":   str,
            "confidence":     float,
            "secondary":      list[str],
            "agent_role":     str,
            "agent_desc":     str,
        }
    """
    from context_agent_factory import (
        TopicAnalyzer, LLMTopicAnalyzer, _AGENT_TEMPLATES
    )

    profile = None
    if llm is not None:
        try:
            profile, _ = LLMTopicAnalyzer(llm=llm).analyze(topic)
        except LLMTopicAnalyzer.LLMAnalysisError:
            profile = None  # fallback bên dưới

    if profile is None:
        profile = TopicAnalyzer().analyze(topic)

    tmpl = _AGENT_TEMPLATES.get(profile.primary_domain, _AGENT_TEMPLATES["general"])

    return {
        "primary_domain": profile.primary_domain,
        "domain_label":   _DOMAIN_LABELS.get(profile.primary_domain, "🧠 Specialist"),
        "confidence":     round(profile.confidence, 2),
        "secondary":      profile.secondary_domains,
        "agent_role":     tmpl["role"],
        "agent_desc":     tmpl.get("goal", "")[:120] + "...",
        "keyword_hits":   profile.keyword_hits,
    }
