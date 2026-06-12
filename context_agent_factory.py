"""
context_agent_factory.py — Dynamic Context-Aware Agent Factory
═══════════════════════════════════════════════════════════════════════
Tự động phân tích topic và sinh ra các Agent chuyên biệt phù hợp,
tích hợp vào pipeline crew.py mà KHÔNG phá vỡ code cũ.

Cách hoạt động:
  1. TopicAnalyzer   — phân tích topic bằng keyword scoring (không tốn LLM call)
  2. ContextProfile  — dataclass mô tả "ngữ cảnh" của topic (domain, sub_domains, depth)
  3. DynamicAgent    — dataclass mô tả một Agent được sinh ra
  4. ContextAgentFactory.build() — trả về list[DynamicAgent] phù hợp với topic

Tích hợp vào crew.py:
  - Gọi ContextAgentFactory(llm, stream_queue).build(topic, search_tools)
  - Nhận list[DynamicAgent], mỗi item có .crewai_agent, .task_description, .role_key
  - Chèn agent + task vào pipeline TRƯỚC writing_task

Domain templates có sẵn:
  technology, finance, healthcare, environment, education,
  politics, science, business, culture, sports, legal
═══════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import queue
    from crewai import Agent, Task, LLM

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Domain keyword map — pure heuristic, không tốn LLM call
# ─────────────────────────────────────────────────────────────────

_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "technology": [
        "ai", "artificial intelligence", "machine learning", "deep learning",
        "llm", "gpt", "chatbot", "robot", "automation", "software", "hardware",
        "blockchain", "crypto", "web3", "cloud", "cybersecurity", "iot",
        "semiconductor", "chip", "quantum", "5g", "metaverse", "ar", "vr",
        "công nghệ", "trí tuệ nhân tạo", "phần mềm", "phần cứng", "mạng",
        "lập trình", "dữ liệu lớn", "big data", "startup", "tech",
    ],
    "finance": [
        "stock", "market", "investment", "bank", "crypto", "bitcoin", "ethereum",
        "economy", "gdp", "inflation", "interest rate", "bond", "fund", "etf",
        "forex", "currency", "fintech", "insurance", "real estate", "mortgage",
        "tài chính", "chứng khoán", "ngân hàng", "đầu tư", "kinh tế", "lãi suất",
        "bất động sản", "tiền tệ", "quỹ", "cổ phiếu", "lạm phát", "tín dụng",
    ],
    "healthcare": [
        "health", "medical", "disease", "cancer", "drug", "vaccine", "hospital",
        "doctor", "patient", "clinical", "pharmaceutical", "mental health",
        "covid", "pandemic", "surgery", "therapy", "diagnosis", "treatment",
        "sức khỏe", "y tế", "bệnh viện", "thuốc", "vaccine", "điều trị",
        "ung thư", "dịch bệnh", "bác sĩ", "phẫu thuật", "tâm lý",
    ],
    "environment": [
        "climate", "carbon", "emission", "renewable energy", "solar", "wind",
        "pollution", "sustainability", "green", "ecosystem", "biodiversity",
        "ocean", "deforestation", "recycling", "esg", "net zero",
        "môi trường", "khí hậu", "năng lượng tái tạo", "ô nhiễm", "rác thải",
        "biến đổi khí hậu", "rừng", "biển", "phát thải", "xanh",
    ],
    "education": [
        "education", "school", "university", "student", "learning", "teaching",
        "curriculum", "edtech", "stem", "literacy", "skill", "training",
        "online learning", "e-learning", "scholarship", "research",
        "giáo dục", "trường học", "học sinh", "sinh viên", "giáo viên",
        "đại học", "học tập", "kỹ năng", "đào tạo", "chương trình học",
    ],
    "politics": [
        "policy", "government", "election", "president", "congress", "law",
        "regulation", "diplomacy", "war", "military", "sanction", "trade war",
        "geopolitics", "democracy", "corruption", "protest",
        "chính trị", "chính phủ", "bầu cử", "luật", "chiến tranh", "ngoại giao",
        "quân sự", "chính sách", "quan hệ quốc tế", "hội nghị",
    ],
    "science": [
        "research", "study", "experiment", "discovery", "physics", "chemistry",
        "biology", "space", "nasa", "astronomy", "genetics", "dna", "neuroscience",
        "particle", "atom", "molecule", "evolution", "climate science",
        "khoa học", "nghiên cứu", "vật lý", "hóa học", "sinh học", "vũ trụ",
        "gen", "não bộ", "thí nghiệm", "khám phá",
    ],
    "business": [
        "company", "startup", "ipo", "merger", "acquisition", "revenue", "profit",
        "strategy", "management", "leadership", "supply chain", "logistics",
        "ecommerce", "retail", "b2b", "saas", "marketing", "brand",
        "doanh nghiệp", "công ty", "khởi nghiệp", "doanh thu", "lợi nhuận",
        "chiến lược", "quản lý", "chuỗi cung ứng", "thương mại điện tử", "bán lẻ",
    ],
    "culture": [
        "culture", "art", "music", "film", "literature", "fashion", "food",
        "tourism", "heritage", "tradition", "religion", "language", "media",
        "entertainment", "social media", "influencer", "trend",
        "văn hóa", "nghệ thuật", "âm nhạc", "điện ảnh", "du lịch",
        "thời trang", "ẩm thực", "di sản", "truyền thống", "giải trí",
    ],
    "legal": [
        "law", "court", "lawsuit", "regulation", "compliance", "contract",
        "intellectual property", "patent", "trademark", "gdpr", "antitrust",
        "criminal", "civil", "judge", "attorney", "legislation",
        "pháp lý", "tòa án", "luật pháp", "hợp đồng", "quy định",
        "sở hữu trí tuệ", "bằng sáng chế", "tuân thủ",
    ],
}

# ─────────────────────────────────────────────────────────────────
# Agent templates theo domain
# Mỗi template: role, goal_template, backstory_template, task_template
# ─────────────────────────────────────────────────────────────────

_AGENT_TEMPLATES: dict[str, dict] = {
    "technology": {
        "role_key": "tech_specialist",
        "role": "Chuyên Gia Công Nghệ & Đổi Mới Sáng Tạo",
        "goal": (
            "Đánh giá chiều sâu kỹ thuật và xu hướng công nghệ trong lĩnh vực {topic}. "
            "Phân tích stack kỹ thuật, mức độ trưởng thành công nghệ, và roadmap phát triển. "
            "So sánh với các giải pháp cạnh tranh toàn cầu. Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là kỹ sư cấp cao và nhà phân tích công nghệ với 15 năm kinh nghiệm "
            "tại các tập đoàn công nghệ lớn (Google, Microsoft, Meta). "
            "Bạn có khả năng đọc hiểu white paper, đánh giá độ chín của công nghệ, "
            "và dự đoán trajectory phát triển dựa trên pattern lịch sử. "
            "Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện đánh giá kỹ thuật chuyên sâu:\n\n"
            "1. **Mức độ trưởng thành công nghệ** (Technology Readiness Level 1-9)\n"
            "2. **Tech stack & kiến trúc** đang được áp dụng phổ biến\n"
            "3. **Rào cản kỹ thuật** và cách các đơn vị tiên phong đang vượt qua\n"
            "4. **Xu hướng R&D** trong 12-18 tháng tới\n"
            "5. **So sánh với giải pháp cạnh tranh** — ai đang dẫn đầu kỹ thuật và tại sao\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ. Dẫn chứng từ kết quả nghiên cứu."
        ),
        "expected_output": (
            "Đánh giá kỹ thuật tiếng Việt 250-350 từ: TRL score, tech stack, "
            "rào cản, xu hướng R&D, so sánh cạnh tranh. Có dẫn chứng cụ thể."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "finance": {
        "role_key": "financial_risk_analyst",
        "role": "Chuyên Gia Phân Tích Rủi Ro Tài Chính",
        "goal": (
            "Đánh giá rủi ro tài chính, định giá, và cơ hội đầu tư liên quan đến {topic}. "
            "Phân tích macro và micro để đưa ra khuyến nghị đầu tư có căn cứ. "
            "Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là CFA charterholder với 12 năm kinh nghiệm tại quỹ đầu tư hàng đầu. "
            "Chuyên về phân tích rủi ro danh mục, mô hình định giá DCF/comparables, "
            "và đọc hiểu chính sách tiền tệ của Fed, ECB, NHNN. "
            "Bạn KHÔNG bao giờ đưa ra khuyến nghị đầu tư không có risk disclosure. "
            "Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện phân tích tài chính:\n\n"
            "1. **Risk Matrix** — Top 5 rủi ro tài chính, xác suất & mức độ ảnh hưởng\n"
            "2. **Định giá** — Benchmark và multiple so với ngành\n"
            "3. **Trigger sự kiện** — Catalyst có thể thay đổi thesis trong 6 tháng\n"
            "4. **Khuyến nghị** — Buy/Hold/Sell với điều kiện kèm theo (không phải tư vấn đầu tư)\n"
            "5. **Stress test** — Kịch bản xấu nhất và tác động lên danh mục\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ. "
            "Disclaimer: không phải tư vấn đầu tư chính thức."
        ),
        "expected_output": (
            "Phân tích tài chính tiếng Việt 250-350 từ: risk matrix, định giá, "
            "catalyst, khuyến nghị có điều kiện, stress test. Kèm disclaimer."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "healthcare": {
        "role_key": "medical_evidence_reviewer",
        "role": "Chuyên Gia Đánh Giá Bằng Chứng Y Khoa",
        "goal": (
            "Đánh giá chất lượng bằng chứng khoa học, hiệu quả lâm sàng, "
            "và tác động chính sách y tế liên quan đến {topic}. "
            "Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là bác sĩ chuyên khoa kiêm nhà nghiên cứu lâm sàng, "
            "đã đọc và đánh giá hơn 1000 RCT, systematic review trong sự nghiệp. "
            "Bạn biết phân biệt correlation và causation, "
            "đọc hiểu p-value, confidence interval, và NNT/NNH. "
            "Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện đánh giá bằng chứng y khoa:\n\n"
            "1. **Mức độ bằng chứng** (Level of Evidence 1a-5) cho các can thiệp chính\n"
            "2. **Hiệu quả lâm sàng** — số liệu NNT, NNH, absolute risk reduction nếu có\n"
            "3. **Khoảng trắng nghiên cứu** — điều gì vẫn chưa được chứng minh rõ ràng\n"
            "4. **Tác động chính sách** — ý nghĩa với hệ thống y tế và người dùng cuối\n"
            "5. **Cảnh báo** — misuse, contraindication, hoặc hype không có căn cứ\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ. Rõ ràng đây là tóm tắt học thuật, "
            "không phải tư vấn y tế cá nhân."
        ),
        "expected_output": (
            "Đánh giá y khoa tiếng Việt 250-350 từ: level of evidence, hiệu quả lâm sàng, "
            "khoảng trắng, tác động chính sách, cảnh báo. Kèm disclaimer."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "environment": {
        "role_key": "climate_policy_analyst",
        "role": "Chuyên Gia Phân Tích Chính Sách Khí Hậu & Môi Trường",
        "goal": (
            "Đánh giá tác động môi trường, chính sách khí hậu, và cơ hội ESG "
            "liên quan đến {topic}. Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là nhà khoa học môi trường kiêm cố vấn chính sách, "
            "từng làm việc với IPCC và các tổ chức quốc tế về biến đổi khí hậu. "
            "Bạn hiểu sâu Paris Agreement, carbon market, và tác động thực tế "
            "của các cam kết net-zero. Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện phân tích môi trường:\n\n"
            "1. **Carbon footprint & tác động khí hậu** — số liệu định lượng\n"
            "2. **Khung chính sách** — quy định hiện hành và đang dự thảo ảnh hưởng trực tiếp\n"
            "3. **Cơ hội ESG** — điểm số ESG ngành, investor interest\n"
            "4. **Nature-based solutions** — tiềm năng tích hợp giải pháp tự nhiên\n"
            "5. **Transition risk** — rủi ro khi chính sách thắt chặt và stranded assets\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ."
        ),
        "expected_output": (
            "Phân tích môi trường tiếng Việt 250-350 từ: carbon impact, chính sách, "
            "cơ hội ESG, nature solutions, transition risk."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "politics": {
        "role_key": "geopolitical_analyst",
        "role": "Chuyên Gia Phân Tích Địa Chính Trị",
        "goal": (
            "Đánh giá bối cảnh địa chính trị, quan hệ quyền lực, và tác động "
            "chính sách quốc tế liên quan đến {topic}. Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là nhà phân tích địa chính trị kỳ cựu, từng làm tư vấn cho "
            "các tổ chức think-tank quốc tế (Council on Foreign Relations, IISS). "
            "Bạn đọc hiểu power dynamics, soft power, và tác động dây chuyền "
            "của các quyết định chính sách. Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện phân tích địa chính trị:\n\n"
            "1. **Bản đồ quyền lực** — các bên liên quan chính và lợi ích đối lập\n"
            "2. **Điểm nóng & ngòi nổ** — yếu tố có thể leo thang tình hình\n"
            "3. **Công cụ ảnh hưởng** — soft power, sanctions, diplomacy đang được dùng\n"
            "4. **Tác động với Việt Nam/ASEAN** — hệ quả khu vực cụ thể\n"
            "5. **Kịch bản 6-12 tháng** — 3 kịch bản với xác suất ước tính\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ. Trung lập, dựa trên dữ liệu."
        ),
        "expected_output": (
            "Phân tích địa chính trị tiếng Việt 250-350 từ: bản đồ quyền lực, "
            "điểm nóng, công cụ ảnh hưởng, tác động ASEAN, 3 kịch bản."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "business": {
        "role_key": "market_strategy_analyst",
        "role": "Chuyên Gia Phân Tích Chiến Lược Thị Trường",
        "goal": (
            "Phân tích competitive landscape, business model innovation, "
            "và cơ hội tăng trưởng của {topic}. Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là consultant chiến lược với 10 năm kinh nghiệm tại McKinsey, "
            "chuyên về market entry, competitive intelligence, và growth strategy. "
            "Bạn sử dụng Porter's Five Forces, Blue Ocean Strategy, và "
            "Jobs-to-be-Done framework thành thạo. Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, thực hiện phân tích chiến lược thị trường:\n\n"
            "1. **Competitive landscape** — Top 5 players, thị phần, moat của từng bên\n"
            "2. **Business model** — Mô hình kiếm tiền đang thắng và tại sao\n"
            "3. **TAM/SAM/SOM** — Ước tính quy mô thị trường\n"
            "4. **Disruptive threat** — Ai/cái gì có thể phá vỡ trật tự hiện tại\n"
            "5. **Khoảng trắng thị trường** — Cơ hội chưa ai khai thác tốt\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ."
        ),
        "expected_output": (
            "Phân tích chiến lược tiếng Việt 250-350 từ: competitive landscape, "
            "business model, TAM, disruptive threat, khoảng trắng thị trường."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    "science": {
        "role_key": "scientific_literature_reviewer",
        "role": "Chuyên Gia Đánh Giá Tài Liệu Khoa Học",
        "goal": (
            "Tổng hợp và đánh giá chất lượng bằng chứng khoa học, "
            "phương pháp nghiên cứu, và ý nghĩa của {topic}. "
            "Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là nhà khoa học với PhD và hơn 50 bài báo peer-reviewed. "
            "Bạn thành thạo đánh giá methodology, statistical power, "
            "replication crisis awareness, và biết phân biệt solid science "
            "với speculative claims. Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, đánh giá tài liệu khoa học:\n\n"
            "1. **Consensus hiện tại** — Cộng đồng khoa học đồng thuận ở điểm nào\n"
            "2. **Tranh luận mở** — Điều gì vẫn còn bất đồng hoặc chưa rõ\n"
            "3. **Methodology nổi bật** — Phương pháp đột phá đang được dùng\n"
            "4. **Roadmap nghiên cứu** — Các câu hỏi nghiên cứu quan trọng chưa có lời giải\n"
            "5. **Ứng dụng thực tiễn** — Từ lab ra thị trường trong bao lâu\n\n"
            "⚠️ Output bằng tiếng Việt, 250-350 từ. Phân biệt rõ fact vs speculation."
        ),
        "expected_output": (
            "Đánh giá khoa học tiếng Việt 250-350 từ: scientific consensus, "
            "tranh luận mở, methodology, roadmap nghiên cứu, timeline ứng dụng."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },

    # Fallback khi không match domain cụ thể
    "general": {
        "role_key": "domain_expert",
        "role": "Chuyên Gia Đánh Giá Chuyên Sâu",
        "goal": (
            "Cung cấp góc nhìn chuyên sâu và đa chiều về {topic}, "
            "bổ sung những khía cạnh mà research và analysis thông thường có thể bỏ qua. "
            "Output PHẢI bằng tiếng Việt."
        ),
        "backstory": (
            "Bạn là chuyên gia đa ngành với kinh nghiệm thực chiến trong nhiều lĩnh vực. "
            "Điểm mạnh của bạn là kết nối các dots từ góc nhìn khác nhau để "
            "tạo ra insight mà chuyên gia đơn ngành thường bỏ lỡ. "
            "Ngôn ngữ làm việc DUY NHẤT: tiếng Việt."
        ),
        "task_description": (
            "📅 Ngày: {current_date}\n\n"
            "Dựa trên nghiên cứu về **{topic}**, cung cấp đánh giá chuyên sâu:\n\n"
            "1. **Góc nhìn ẩn** — Điều gì đang xảy ra mà ít được chú ý\n"
            "2. **Second-order effects** — Tác động gián tiếp và dài hạn\n"
            "3. **Analogy lịch sử** — Sự kiện/xu hướng tương tự trong quá khứ và bài học\n"
            "4. **Wild card** — Yếu tố ngạc nhiên có thể đảo lộn mọi dự đoán\n"
            "5. **Điểm mù** — Những gì chúng ta KHÔNG biết về topic này\n\n"
            "⚠️ Output bằng tiếng Việt, 200-300 từ. Sáng tạo nhưng có căn cứ."
        ),
        "expected_output": (
            "Đánh giá chuyên sâu tiếng Việt 200-300 từ: góc nhìn ẩn, "
            "second-order effects, analogy lịch sử, wild card, điểm mù."
        ),
        "insert_before": "writing_task",
        "provides_context_to": ["writing_task"],
    },
}


# ─────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────

@dataclass
class ContextProfile:
    """Kết quả phân tích ngữ cảnh của topic."""
    topic: str
    primary_domain: str          # domain chính được detect
    secondary_domains: list[str] = field(default_factory=list)
    confidence: float = 0.0      # 0.0 - 1.0
    keyword_hits: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"ContextProfile(topic='{self.topic}', "
            f"primary='{self.primary_domain}', "
            f"confidence={self.confidence:.2f}, "
            f"secondary={self.secondary_domains})"
        )


@dataclass
class DynamicAgent:
    """
    Một Agent động được sinh ra bởi ContextAgentFactory.
    Chứa đủ thông tin để tạo crewai.Agent + crewai.Task.
    """
    role_key: str
    role: str
    goal: str
    backstory: str
    task_description: str
    expected_output: str
    domain: str
    insert_before: str = "writing_task"
    provides_context_to: list[str] = field(default_factory=list)

    # Được set sau khi crewai.Agent được tạo
    crewai_agent: object = field(default=None, repr=False)
    crewai_task: object  = field(default=None, repr=False)


# ─────────────────────────────────────────────────────────────────
# TopicAnalyzer — phân tích topic bằng keyword scoring
# ─────────────────────────────────────────────────────────────────

class TopicAnalyzer:
    """
    Legacy: phân tích topic bằng keyword scoring (không tốn LLM call).
    Vẫn giữ để dùng trong preview_context() — không cần LLM khi chỉ preview sidebar.
    """

    def analyze(self, topic: str) -> ContextProfile:
        topic_lower = topic.lower()
        words = set(re.findall(r"\b\w+\b", topic_lower))

        scores: dict[str, int] = {}
        keyword_hits: dict[str, int] = {}

        for domain, keywords in _DOMAIN_KEYWORDS.items():
            hits = 0
            for kw in keywords:
                if " " in kw:
                    if kw in topic_lower:
                        hits += 2
                elif kw in words:
                    hits += 1
            scores[domain] = hits
            keyword_hits[domain] = hits

        sorted_domains = sorted(scores.items(), key=lambda x: -x[1])
        best_domain, best_score = sorted_domains[0]

        total_hits = sum(scores.values()) or 1
        confidence = best_score / total_hits if total_hits > 0 else 0.0
        confidence = min(confidence * 2.5, 1.0)

        secondary = [
            d for d, s in sorted_domains[1:4]
            if s > 0 and s >= best_score * 0.5
        ]

        if best_score == 0:
            best_domain = "general"
            confidence = 0.0

        logger.info(
            f"[TopicAnalyzer/keyword] topic='{topic}' → "
            f"primary='{best_domain}' (score={best_score}, conf={confidence:.2f})"
        )

        return ContextProfile(
            topic=topic,
            primary_domain=best_domain,
            secondary_domains=secondary,
            confidence=confidence,
            keyword_hits={k: v for k, v in keyword_hits.items() if v > 0},
        )


# ─────────────────────────────────────────────────────────────────
# LLMTopicAnalyzer — phân tích topic bằng LLM call (JSON output)
# ─────────────────────────────────────────────────────────────────

_VALID_DOMAINS = list(_AGENT_TEMPLATES.keys())  # bao gồm "general"

_LLM_ANALYSIS_PROMPT = """\
Bạn là một hệ thống phân tích topic nghiên cứu. Nhiệm vụ: phân tích topic và chọn domain template \
phù hợp nhất, đồng thời tạo nội dung tùy chỉnh cho specialist agent.

TOPIC: {topic}

DOMAIN HỢP LỆ (chỉ được chọn trong danh sách này):
{domain_list}

NHIỆM VỤ:
1. Chọn primary_domain phù hợp nhất với topic
2. Chọn tối đa 2 secondary_domains (có thể để rỗng)
3. Đánh giá confidence từ 0.0 đến 1.0
4. Tạo role/goal/backstory/task_description TÙY CHỈNH cho topic này \
   (dựa trên domain đã chọn nhưng CUSTOMIZE cụ thể cho "{topic}")

YÊU CẦU JSON (trả về ĐÚNG format này, KHÔNG có markdown fence, KHÔNG có text thừa):
{{
  "primary_domain": "<domain>",
  "secondary_domains": ["<domain>", "<domain>"],
  "confidence": <float 0.0-1.0>,
  "reasoning": "<1 câu giải thích tại sao chọn domain này>",
  "custom": {{
    "role": "<Tên vai trò chuyên biệt, tiếng Việt, phù hợp với topic>",
    "goal": "<Mục tiêu cụ thể cho topic này, tiếng Việt, 1-2 câu>",
    "backstory": "<Background chuyên gia phù hợp với topic, tiếng Việt, 2-3 câu>",
    "task_description": "<Nhiệm vụ cụ thể 4-5 điểm, tiếng Việt, đề cập trực tiếp đến '{topic}'>",
    "expected_output": "<Mô tả output mong muốn, tiếng Việt, 1 câu>"
  }}
}}
"""


class LLMTopicAnalyzer:
    """
    Phân tích topic bằng LLM call — trả về ContextProfile + custom agent fields.
    - Gọi LLM với structured JSON prompt
    - Parse response → ContextProfile + custom overrides
    - Nếu lỗi → raise LLMAnalysisError để factory xử lý
    """

    class LLMAnalysisError(Exception):
        pass

    def __init__(self, llm, stream_queue=None):
        self.llm          = llm
        self.stream_queue = stream_queue

    def _push(self, msg_type: str, content: str) -> None:
        if self.stream_queue:
            try:
                self.stream_queue.put_nowait((msg_type, content))
            except Exception:
                pass

    def analyze(self, topic: str) -> tuple[ContextProfile, dict]:
        """
        Returns:
            (ContextProfile, custom_fields)
            custom_fields: dict với keys role/goal/backstory/task_description/expected_output
                           Nếu LLM không cung cấp custom → dict rỗng (dùng template gốc)
        """
        import json

        domain_list = "\n".join(f"  - {d}" for d in _VALID_DOMAINS)
        prompt = _LLM_ANALYSIS_PROMPT.format(
            topic=topic,
            domain_list=domain_list,
        )

        self._push("verbose", f"[LLMAnalyzer] Đang phân tích topic với LLM...")
        logger.info(f"[LLMTopicAnalyzer] Gọi LLM để phân tích topic='{topic}'")

        # ── Gọi LLM ───────────────────────────────────────────────
        try:
            raw_response: str = self.llm.call([{"role": "user", "content": prompt}])
        except Exception as e:
            raise LLMTopicAnalyzer.LLMAnalysisError(
                f"LLM call thất bại khi phân tích topic: {e}"
            ) from e

        # ── Parse JSON ────────────────────────────────────────────
        # Xóa markdown fence nếu LLM trả về ```json ... ```
        raw_text = raw_response.strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```[a-zA-Z]*\n?", "", raw_text)
            raw_text = re.sub(r"\n?```$", "", raw_text.strip())

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as e:
            # Thử extract JSON object từ trong response
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    raise LLMTopicAnalyzer.LLMAnalysisError(
                        f"Không parse được JSON từ LLM response: {e}\n"
                        f"Response (100 ký tự đầu): {raw_text[:100]}"
                    )
            else:
                raise LLMTopicAnalyzer.LLMAnalysisError(
                    f"LLM không trả về JSON hợp lệ: {e}\n"
                    f"Response (100 ký tự đầu): {raw_text[:100]}"
                )

        # ── Validate domain ───────────────────────────────────────
        primary = data.get("primary_domain", "general")
        if primary not in _VALID_DOMAINS:
            logger.warning(
                f"[LLMTopicAnalyzer] domain '{primary}' không hợp lệ → fallback 'general'"
            )
            primary = "general"

        secondary = [
            d for d in data.get("secondary_domains", [])
            if d in _VALID_DOMAINS and d != primary
        ][:2]

        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        reasoning  = data.get("reasoning", "")
        custom     = data.get("custom", {})

        logger.info(
            f"[LLMTopicAnalyzer] topic='{topic}' → "
            f"primary='{primary}' (conf={confidence:.2f}), "
            f"secondary={secondary}, reasoning='{reasoning}'"
        )
        self._push(
            "verbose",
            f"[LLMAnalyzer] Domain: {primary} (conf {int(confidence*100)}%) — {reasoning}"
        )

        profile = ContextProfile(
            topic=topic,
            primary_domain=primary,
            secondary_domains=secondary,
            confidence=confidence,
            keyword_hits={},   # LLM-based, không dùng keyword_hits
        )

        return profile, custom


# ─────────────────────────────────────────────────────────────────
# ContextAgentFactory — tạo Dynamic Agents từ ContextProfile
# ─────────────────────────────────────────────────────────────────

class ContextAgentFactory:
    """
    Factory chính: phân tích topic → sinh Agent phù hợp → trả về DynamicAgent list.

    Tích hợp vào crew.py:
    ─────────────────────
        factory = ContextAgentFactory(llm=self.llm, stream_queue=self.stream_queue)
        dynamic_agents = factory.build(topic, search_tools=self.search_tools)

        for da in dynamic_agents:
            # da.crewai_agent, da.crewai_task đã được tạo sẵn
            # Chèn vào agents list và tasks list của Crew
    """

    def __init__(
        self,
        llm=None,
        stream_queue=None,
        max_agents: int = 1,     # Số agent động tối đa (1 để tránh token overload)
        lang_rule: str = "",     # Language enforcement string từ crew.py
    ):
        self.llm          = llm
        self.stream_queue = stream_queue
        self.max_agents   = max_agents
        self.lang_rule    = lang_rule or (
            "\n\n🔴 QUY TẮC NGÔN NGỮ BẮT BUỘC: "
            "Bạn PHẢI trả lời và viết toàn bộ output bằng TIẾNG VIỆT. "
            "TUYỆT ĐỐI không dùng tiếng Trung (Chinese), không dùng tiếng Anh "
            "trong phần nội dung chính."
        )
        # LLMTopicAnalyzer là analyzer chính — tạo lazy trong build()
        # vì llm có thể thay đổi giữa các retry
        self._last_profile: ContextProfile | None = None
        self._last_custom: dict = {}

    def _push(self, msg_type: str, content: str) -> None:
        if self.stream_queue:
            try:
                self.stream_queue.put_nowait((msg_type, content))
            except Exception:
                pass

    def _fill(self, text: str, topic: str) -> str:
        from datetime import datetime
        now = datetime.now()
        return (
            text
            .replace("{topic}",         topic)
            .replace("{current_date}",  now.strftime("%d/%m/%Y"))
            .replace("{current_year}",  str(now.year))
            .replace("{current_month}", now.strftime("%m/%Y"))
        )

    def analyze(self, topic: str) -> ContextProfile:
        """
        Phân tích topic bằng LLM (nếu llm có sẵn).
        Fallback về keyword analyzer nếu LLM chưa được cấu hình hoặc gọi thất bại.
        """
        if self.llm is not None:
            try:
                llm_analyzer = LLMTopicAnalyzer(llm=self.llm, stream_queue=self.stream_queue)
                profile, custom = llm_analyzer.analyze(topic)
                self._last_profile = profile
                self._last_custom  = custom
                return self._last_profile
            except LLMTopicAnalyzer.LLMAnalysisError as e:
                logger.warning(
                    f"[ContextAgentFactory.analyze] LLM thất bại, fallback keyword: {e}"
                )
                self._push("verbose",
                    f"[ContextAnalyzer] LLM lỗi khi preview, dùng keyword fallback: {str(e)[:80]}"
                )
        # Fallback: keyword-based (không cần LLM)
        self._last_profile = TopicAnalyzer().analyze(topic)
        return self._last_profile

    def build(
        self,
        topic: str,
        search_tools: list | None = None,
        context_tasks: list | None = None,    # tasks làm context cho dynamic task
    ) -> list[DynamicAgent]:
        """
        Phân tích topic bằng LLM → chọn domain template + customize → tạo crewai.Agent + Task.

        Flow:
          1. LLMTopicAnalyzer.analyze(topic) → (ContextProfile, custom_fields)
          2. Chọn template từ _AGENT_TEMPLATES[domain]
          3. Override template fields bằng custom_fields từ LLM
          4. Tạo crewai.Agent + crewai.Task
          5. Lỗi LLM → push warning → return []

        Parameters
        ----------
        topic:         Chủ đề nghiên cứu
        search_tools:  Tools tìm kiếm (thường KHÔNG truyền vào specialist)
        context_tasks: Tasks cần làm context (thường [research_task, analysis_task])

        Returns
        -------
        list[DynamicAgent] — đã có .crewai_agent và .crewai_task
        """
        try:
            from crewai import Agent, Task
        except ImportError:
            logger.error("[ContextAgentFactory] crewai chưa được install.")
            return []

        # ── Bước 1: Gọi LLM để phân tích topic ──────────────────
        llm_analyzer = LLMTopicAnalyzer(llm=self.llm, stream_queue=self.stream_queue)
        try:
            profile, custom = llm_analyzer.analyze(topic)
        except LLMTopicAnalyzer.LLMAnalysisError as e:
            err_msg = str(e)
            logger.error(f"[ContextAgentFactory] LLM analysis thất bại: {err_msg}")
            self._push("warning",
                f"⚠️ Dynamic Agent: LLM không phân tích được topic — {err_msg[:120]}. "
                f"Bỏ qua specialist, tiếp tục pipeline cơ bản."
            )
            return []

        self._last_profile = profile
        self._last_custom  = custom

        # ── Bước 2: Chọn domains để spawn ────────────────────────
        domains_to_use: list[str] = []
        if profile.primary_domain in _AGENT_TEMPLATES:
            domains_to_use.append(profile.primary_domain)

        for sd in profile.secondary_domains:
            if len(domains_to_use) >= self.max_agents:
                break
            if sd in _AGENT_TEMPLATES and sd != profile.primary_domain:
                domains_to_use.append(sd)

        if not domains_to_use:
            domains_to_use = ["general"]

        # Push thông tin cho UI
        self._push(
            "context_agents_detected",
            f"{profile.primary_domain}|||{','.join(profile.secondary_domains)}|||"
            f"{profile.confidence:.2f}|||{','.join(domains_to_use)}"
        )
        logger.info(f"[ContextAgentFactory] Spawning agents for domains: {domains_to_use}")

        dynamic_agents: list[DynamicAgent] = []
        ff = lambda t: self._fill(t, topic)

        for domain in domains_to_use[:self.max_agents]:
            tmpl = _AGENT_TEMPLATES[domain]

            # ── Bước 3: Merge template + LLM custom fields ───────
            # LLM custom override template nếu có giá trị hợp lệ
            role     = custom.get("role", "").strip()     or tmpl["role"]
            goal     = custom.get("goal", "").strip()     or ff(tmpl["goal"])
            backstory= custom.get("backstory", "").strip()or ff(tmpl["backstory"])
            task_desc= custom.get("task_description", "").strip() or ff(tmpl["task_description"])
            exp_out  = custom.get("expected_output", "").strip()  or tmpl["expected_output"]

            # Đảm bảo topic xuất hiện trong task nếu LLM quên
            if topic.lower() not in task_desc.lower():
                task_desc = f"**Topic: {topic}**\n\n" + task_desc

            da = DynamicAgent(
                role_key=tmpl["role_key"],
                role=role,
                goal=goal + self.lang_rule,
                backstory=backstory + self.lang_rule,
                task_description=task_desc,
                expected_output=exp_out,
                domain=domain,
                insert_before=tmpl.get("insert_before", "writing_task"),
                provides_context_to=tmpl.get("provides_context_to", ["writing_task"]),
            )

            # ── Bước 4: Tạo crewai.Agent + Task ─────────────────
            da.crewai_agent = Agent(
                role=da.role,
                goal=da.goal,
                backstory=da.backstory,
                llm=self.llm,
                tools=[],
                verbose=True,
                allow_delegation=False,
                max_iter=3,
            )

            da.crewai_task = Task(
                description=da.task_description,
                expected_output=da.expected_output,
                agent=da.crewai_agent,
                context=context_tasks or [],
            )

            dynamic_agents.append(da)
            logger.info(
                f"[ContextAgentFactory] Created (LLM): role='{da.role}' "
                f"(domain={domain}, conf={profile.confidence:.2f})"
            )

        return dynamic_agents

    @property
    def last_profile(self) -> ContextProfile | None:
        return self._last_profile
