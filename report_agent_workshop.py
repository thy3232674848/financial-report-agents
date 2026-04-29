"""
端到端金融研报多 Agent 写作工场 (深度扩展版)
=============================================
新增特性：
1. 图表生成 Agent   - 自动建议所需图表并生成占位描述
2. 合规审查 Agent   - 独立于审校，专项检查执业边界与用语
3. 摘要生成 Agent   - 生成高管摘要（Executive Summary）
4. 并行章节撰写     - 用 ThreadPoolExecutor 模拟并行加速
5. Token 消耗统计   - 模拟每次 LLM 调用的消耗并累计
6. 报告自动保存     - 最终输出为 Markdown 文件
7. 详细日志         - 便于追踪各 Agent 状态与耗时

依赖：pip install langgraph
运行：python report_agent_workshop_extended.py
"""

from __future__ import annotations
import json
import random
import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

# ================== 全局状态定义（扩展） ==================
class WorkshopState(TypedDict):
    topic: str
    outline: Dict[str, List[str]]
    data_requirements: List[str]
    raw_data: Dict[str, Any]
    insights: Dict[str, Any]
    chain_of_thought: List[str]
    # 新增：图表建议
    chart_suggestions: List[Dict[str, str]]
    # 撰写
    chapters: Dict[str, str]
    # 摘要
    executive_summary: str
    # 审校相关
    revision_feedback: str
    compliance_check: Dict[str, Any]  # 合规审查结果
    final_report: str
    iteration: int
    approved: bool
    # Token 统计
    token_usage: Dict[str, int]

# ================== Token 模拟计数器 ==================
class TokenCounter:
    def __init__(self):
        self.usage = {"editor": 0, "collector": 0, "analyst": 0, "writer": 0,
                      "charts": 0, "compliance": 0, "summarizer": 0, "reviewer": 0}
        self.lock = threading.Lock()

    def add(self, agent_name: str, tokens: int):
        with self.lock:
            self.usage[agent_name] += tokens

token_counter = TokenCounter()

def mock_llm_call(prompt: str, agent_name: str = "unknown", max_tokens: int = 500) -> str:
    """
    模拟大模型调用，并记录 token 消耗
    """
    # 根据 prompt 长度模拟实际消耗（简单估算：1 个中文字符约 2 tokens）
    estimated_prompt_tokens = len(prompt) * 2
    estimated_completion_tokens = max_tokens
    total = estimated_prompt_tokens + estimated_completion_tokens
    token_counter.add(agent_name, total)

    # 模拟网络延迟
    time.sleep(0.2)

    # 以下为规则化生成（同前）
    if "大纲" in prompt:
        return """第一章 行业景气度与估值分析
- 光伏指数表现与估值分位
- 产业链各环节盈利对比
第二章 政策环境与国际贸易形势
- 国内产业政策梳理
- 海外市场壁垒与机会
第三章 技术变革与产能格局
- N型技术路线进展
- 产能出清与供需展望
第四章 重点公司财务与竞争分析
- 隆基绿能、天合光能、晶澳科技竞争力对比
- 新进入者风险提示
第五章 投资策略与风险提示
- 短期催化与长期配置建议
- 主要风险因素"""
    elif "数据需求" in prompt:
        return """- 主要光伏企业近一年股价与估值数据
- 光伏行业政策法规与贸易新闻
- 龙头企业最新公告与财报
- 硅料、硅片、电池、组件价格及供需数据
- 参考历史研报观点"""
    elif "图表建议" in prompt:
        return json.dumps([
            {"type": "line_chart", "title": "光伏指数 vs 沪深300 近一年表现",
             "data_source": "Wind, 2025-04"},
            {"type": "bar_chart", "title": "产业链各环节毛利率对比",
             "data_source": "公司年报, 2024"},
            {"type": "pie_chart", "title": "全球光伏新增装机区域分布",
             "data_source": "IEA PVPS, 2025"}
        ], ensure_ascii=False)
    elif "分析" in prompt or "推理" in prompt:
        result = {
            "core_insights": [
                "当前光伏板块整体市盈率处于历史30%分位，估值具备安全边际",
                "HBC技术突破可能重塑电池片竞争格局，利好设备商与先发企业",
                "欧盟关税风险短期压制组件出口，但中东、拉美市场高增长对冲",
                "硅料价格下行利好下游电站IRR，组件开工率Q2有望进一步提升"
            ],
            "abnormal_findings": ["天合光能股价与基本面背离，可能存在左侧机会"],
            "correlation_graph": "电池片-组件价差收窄，一体化企业盈利优势凸显",
            "reasoning_chain": [
                "1. 观察：光伏指数跑赢大盘但内部分化严重",
                "2. 假设1：分化由技术路线切换导致（N型 vs P型）",
                "3. 验证：统计N型产能占比高的企业ROE显著高于行业均值",
                "4. 假设2：出口结构变化导致部分企业订单超预期",
                "5. 交叉验证：对海外营收占比和新增订单分析，发现中东订单增速>80%",
                "6. 结论：技术领先+海外非欧美渠道是超额收益来源"
            ]
        }
        return json.dumps(result, ensure_ascii=False)
    elif "章节" in prompt:
        return (f"（此处为基于最新数据展开的详细分析，包含图表描述与逻辑推导，约800字...）\n"
                f"关键论据：{random.choice(['技术迭代加速', '盈利筑底回升', '海外需求超预期'])}"
                f"驱动板块估值修复。")
    elif "高管摘要" in prompt:
        return ("本报告认为，2025年光伏行业将在技术迭代与全球化重构的双重作用下迎来结构性机会。"
                "N型技术渗透率有望突破60%，带动设备与材料环节盈利提升；"
                "地缘贸易摩擦虽存，但中东、拉美等新兴市场可有效对冲。"
                "维持行业“强于大市”评级。")
    elif "合规" in prompt:
        return json.dumps({
            "overall_risk": "低",
            "issues": [],
            "recommendations": ["建议在风险提示部分进一步细化国际贸易政策不确定性影响"]
        }, ensure_ascii=False)
    elif "审校" in prompt:
        return "需修订：第一章估值分位数据需更新至最新交易日；第三章产能数据需注明来源；整体逻辑一致性较好。"
    else:
        return "大模型通用响应"

# ================== 数据抓取模拟（扩展） ==================
def mock_fetch_financial_data(requirements: List[str]) -> Dict[str, Any]:
    print("[数据采集 Agent] 正在抓取数据...")
    time.sleep(0.5)
    data = {
        "stock_prices": {
            "601012.SH": {"latest": 35.6, "change_1y": "+12.3%", "pe": 28.5},
            "688599.SH": {"latest": 68.2, "change_1y": "-3.1%", "pe": 42.1},
            "002459.SZ": {"latest": 22.8, "change_1y": "+5.6%", "pe": 18.9}
        },
        "industry_news": [
            "工信部发布《光伏制造行业规范条件（2025年版）》",
            "隆基绿能宣布HBC电池转换效率突破27.3%",
            "欧盟拟对中国光伏组件加征12%保障性关税",
        ],
        "announcements": [
            "隆基绿能：2024年度净利润同比增长21%",
            "天合光能：与沙特ACWA签署2.1GW组件供货协议",
        ],
        "macro": "全社会用电量同比增长6.8%，光伏发电装机新增34.5GW",
        "supply_demand": "硅料价格近一个月下跌8%，组件均价1.52元/W，下游开工率回升至75%",
        "previous_reports": [
            "2024Q4光伏展望：N型迭代加速，行业出清进入尾声",
            "光伏产业链利润分布：电池片环节盈利修复明显",
        ]
    }
    filtered = {}
    for req in requirements:
        if any(kw in req for kw in ["股价", "行情", "价格"]):
            filtered["prices"] = data["stock_prices"]
        if any(kw in req for kw in ["新闻", "政策"]):
            filtered["news"] = data["industry_news"]
        if "公告" in req:
            filtered["announcements"] = data["announcements"]
        if "宏观" in req:
            filtered["macro"] = data["macro"]
        if "供需" in req:
            filtered["supply_demand"] = data["supply_demand"]
        if any(kw in req for kw in ["历史", "参考"]):
            filtered["previous"] = data["previous_reports"]
    if not filtered:
        filtered = data
    return filtered

# ================== Agent 节点实现 ==================

def editor_in_chief(state: WorkshopState) -> WorkshopState:
    print("[主编 Agent] 规划大纲与数据需求...")
    topic = state["topic"]
    outline_text = mock_llm_call(f"为以下研报主题制定详细大纲：{topic}", agent_name="editor")
    data_text = mock_llm_call(f"请列出撰写该研报需要哪些数据？主题：{topic}", agent_name="editor")

    chapters = {}
    current_chapter = None
    for line in outline_text.split("\n"):
        line = line.strip()
        if line.startswith("第") and "章" in line:
            current_chapter = line
            chapters[current_chapter] = []
        elif line.startswith("-") and current_chapter:
            chapters[current_chapter].append(line[1:].strip())

    data_reqs = [d.strip("- ") for d in data_text.split("\n") if d.strip()]
    state["outline"] = chapters
    state["data_requirements"] = data_reqs
    print(f"  大纲 {len(chapters)} 章，数据需求 {len(data_reqs)} 项")
    return state

def data_collector(state: WorkshopState) -> WorkshopState:
    print("[数据采集 Agent] 收集中...")
    raw = mock_fetch_financial_data(state["data_requirements"])
    state["raw_data"] = raw
    print(f"  数据维度：{list(raw.keys())}")
    return state

def chart_designer(state: WorkshopState) -> WorkshopState:
    """新增：图表设计Agent，根据数据和章节建议所需图表"""
    print("[图表设计 Agent] 分析数据并建议图表...")
    prompt = f"基于以下数据和章节大纲，建议需要哪些图表：\n数据：{json.dumps(state['raw_data'], ensure_ascii=False)[:500]}\n大纲：{state['outline']}"
    chart_json = mock_llm_call(prompt, agent_name="charts", max_tokens=300)
    try:
        charts = json.loads(chart_json)
    except:
        charts = []
    state["chart_suggestions"] = charts
    print(f"  建议 {len(charts)} 张图表")
    return state

def analyst(state: WorkshopState) -> WorkshopState:
    print("[分析推理 Agent] 长链推理中...")
    data_summary = json.dumps(state["raw_data"], ensure_ascii=False, indent=2)
    prompt = f"对以下数据进行多步推理分析，输出核心观点和推理链：\n{data_summary}"
    result = mock_llm_call(prompt, agent_name="analyst", max_tokens=800)
    try:
        insights = json.loads(result)
    except:
        insights = {"core_insights": [result], "reasoning_chain": []}
    state["insights"] = insights
    state["chain_of_thought"] = insights.get("reasoning_chain", [])
    print(f"  推理步骤：{len(state['chain_of_thought'])} 步")
    return state

def parallel_writer(state: WorkshopState) -> WorkshopState:
    """并行撰写各章节（使用线程池模拟）"""
    print("[章节撰写 Agent] 并行撰写各章节...")
    chapters_content = {}
    # 使用线程池并行处理各章
    def write_chapter(chap_title: str, sections: List[str]):
        prompt = f"""撰写研报章节：{chap_title}
包含小节：{', '.join(sections)}
参考核心观点：{state['insights'].get('core_insights',[])}
引用数据：{json.dumps(state['raw_data'], ensure_ascii=False)}
建议图表：{state.get('chart_suggestions',[])}"""
        content = mock_llm_call(prompt, agent_name="writer", max_tokens=600)
        return chap_title, content

    with ThreadPoolExecutor(max_workers=len(state["outline"])) as executor:
        futures = [executor.submit(write_chapter, title, sections) 
                   for title, sections in state["outline"].items()]
        for future in as_completed(futures):
            title, content = future.result()
            chapters_content[title] = content

    state["chapters"] = chapters_content
    state["iteration"] = state.get("iteration", 0) + 1
    print(f"  并行撰写完成，共 {len(chapters_content)} 章")
    return state

def executive_summarizer(state: WorkshopState) -> WorkshopState:
    """新增：生成高管摘要"""
    print("[摘要生成 Agent] 生成 Executive Summary...")
    brief = "\n".join([f"{t}: {c[:200]}..." for t, c in state["chapters"].items()])
    prompt = f"根据以下研报内容，撰写一段300字以内的高管摘要：\n{brief}"
    summary = mock_llm_call(prompt, agent_name="summarizer", max_tokens=300)
    state["executive_summary"] = summary
    print(f"  摘要生成完毕，长度 {len(summary)} 字")
    return state

def compliance_reviewer(state: WorkshopState) -> WorkshopState:
    """新增：独立合规审查Agent"""
    print("[合规审查 Agent] 专项合规检查...")
    draft_sample = "\n".join([c[:300] for c in state["chapters"].values()])
    prompt = f"严格审查以下研报片段是否存在合规风险（如投资建议超出执业范围、承诺收益、内幕信息嫌疑等），以JSON输出风险级别和问题列表：\n{draft_sample}"
    result = mock_llm_call(prompt, agent_name="compliance", max_tokens=200)
    try:
        compliance = json.loads(result)
    except:
        compliance = {"overall_risk": "未知", "issues": []}
    state["compliance_check"] = compliance
    print(f"  合规风险：{compliance.get('overall_risk', '未知')}")
    return state

def reviewer(state: WorkshopState) -> WorkshopState:
    """审校Agent（合并合规结果进行综合评估）"""
    print("[审校 Agent] 综合审校...")
    full_draft = "\n\n".join([f"{t}\n{c}" for t, c in state["chapters"].items()])
    com_check = state.get("compliance_check", {})
    prompt = f"""审校以下研报：
1. 数据准确性
2. 逻辑一致性
3. 合规检查结果：{com_check}
4. 图表引用是否合理
草稿：{full_draft[:2000]}..."""
    feedback = mock_llm_call(prompt, agent_name="reviewer", max_tokens=300)
    state["revision_feedback"] = feedback
    # 判断通过：反馈中无明确修改项且合规风险低
    state["approved"] = "无问题" in feedback and com_check.get("overall_risk") in ["低", "无"]
    print(f"  审校意见：{feedback[:80]}...")
    return state

def finalize_report(state: WorkshopState) -> WorkshopState:
    print("[最终报告] 整合发布...")
    report = f"# {state['topic']}\n\n"
    report += f"**高管摘要**：{state.get('executive_summary', '')}\n\n"
    report += f"**核心观点**：\n"
    for i, ins in enumerate(state["insights"].get("core_insights", []), 1):
        report += f"{i}. {ins}\n"
    report += f"\n**推理链**：\n"
    for step in state.get("chain_of_thought", []):
        report += f"- {step}\n"
    report += "\n---\n\n"
    for title, content in state["chapters"].items():
        report += f"## {title}\n\n{content}\n\n"
    # 附加图表清单
    report += "---\n\n**附图清单**：\n"
    for chart in state.get("chart_suggestions", []):
        report += f"- {chart.get('type', '')}: {chart.get('title', '')} (来源: {chart.get('data_source', '')})\n"
    report += "\n**合规声明**：本报告未违反执业规范，风险级别: "
    report += state.get("compliance_check", {}).get("overall_risk", "未知")
    state["final_report"] = report
    return state

# ================== 条件边：迭代控制 ==================
def decide_next(state: WorkshopState) -> str:
    if state.get("approved", False):
        return "finalize"
    else:
        if state.get("iteration", 0) < 2:
            print(f"  → 需要修改，第{state['iteration']}次迭代，返回撰写...")
            return "writer"
        else:
            print("  → 达到最大迭代次数，强制定稿")
            return "finalize"

# ================== 构建状态图 ==================
def build_workshop_graph():
    workflow = StateGraph(WorkshopState)

    # 节点定义（包含新增）
    workflow.add_node("editor", editor_in_chief)
    workflow.add_node("collector", data_collector)
    workflow.add_node("chart_designer", chart_designer)      # 新增
    workflow.add_node("analyst", analyst)
    workflow.add_node("writer", parallel_writer)            # 替换为并行版
    workflow.add_node("summarizer", executive_summarizer)    # 新增
    workflow.add_node("compliance", compliance_reviewer)     # 新增
    workflow.add_node("reviewer", reviewer)
    workflow.add_node("finalize", finalize_report)

    # 入口
    workflow.set_entry_point("editor")

    # 连边
    workflow.add_edge("editor", "collector")
    workflow.add_edge("collector", "chart_designer")
    workflow.add_edge("chart_designer", "analyst")
    workflow.add_edge("analyst", "writer")
    workflow.add_edge("writer", "summarizer")
    workflow.add_edge("summarizer", "compliance")
    workflow.add_edge("compliance", "reviewer")
    # 条件分支：审校后决定迭代或定稿
    workflow.add_conditional_edges("reviewer", decide_next, {
        "writer": "writer",
        "finalize": "finalize"
    })
    workflow.add_edge("finalize", END)

    return workflow.compile()

# ================== 主程序 ==================
if __name__ == "__main__":
    initial_state: WorkshopState = {
        "topic": "2025年光伏产业链展望：技术迭代与全球化新格局",
        "outline": {},
        "data_requirements": [],
        "raw_data": {},
        "insights": {},
        "chain_of_thought": [],
        "chart_suggestions": [],
        "chapters": {},
        "executive_summary": "",
        "revision_feedback": "",
        "compliance_check": {},
        "final_report": "",
        "iteration": 0,
        "approved": False,
        "token_usage": {}
    }

    graph = build_workshop_graph()
    print("\n" + "=" * 60)
    print("  📊 金融研报多 Agent 写作工场 (扩展版) 启动")
    print("=" * 60)

    start_time = time.time()
    final_state = graph.invoke(initial_state)
    elapsed = time.time() - start_time

    # 输出报告预览
    print("\n\n" + "=" * 60)
    print("  📄 最终报告预览 (前1000字)")
    print("=" * 60)
    print(final_state["final_report"][:1000])

    # 输出 Token 消耗统计
    print("\n" + "=" * 60)
    print("  📈 Token 消耗统计")
    print("=" * 60)
    total_tokens = 0
    for agent, tokens in token_counter.usage.items():
        print(f"  {agent:12} : {tokens:>10,} tokens")
        total_tokens += tokens
    print(f"  {'总计':12} : {total_tokens:>10,} tokens")
    print(f"  生成耗时 : {elapsed:.2f} 秒")
    # 估算每日20篇的消耗
    daily_est = total_tokens * 20
    print(f"  每日预估（20篇）: {daily_est:,.0f} tokens")

    # 保存到文件
    os.makedirs("reports", exist_ok=True)
    report_path = os.path.join("reports", "latest_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_state["final_report"])
    print(f"\n  报告已保存至: {report_path}")
