"""Curated registry of company-hosted flagship events and major industry conferences.

Used by Level 4 Chart 8 ("下一阶段重要事件") to surface upcoming company-centered
flagship events (e.g. NVIDIA GTC, Microsoft Build/Ignite, AWS re:Invent, Apple WWDC)
and major industry conferences where each AI-universe company holds keynotes or
core ecosystem roles. Recurring annual events are projected dynamically onto their
next upcoming calendar window and clearly labeled as recurring windows unless an
official exact date announcement is also detected from live feeds.
"""
from __future__ import annotations

from datetime import date
from typing import Any

# Each entry:
# {
#   "title": str,
#   "month": int (1..12),
#   "window_label": str (optional human description like "3月中旬"),
#   "role": str ("公司主场" | "核心参会"),
#   "detail": str,
#   "url": str | None,
# }

COMPANY_FLAGSHIP_EVENTS: dict[str, list[dict[str, Any]]] = {
    "NVDA": [
        {"title": "NVIDIA GTC（春季主题演讲 & AI 路线图发布）", "month": 3, "role": "公司主场", "detail": "黄仁勋年度核心主题演讲，发布新一代 GPU / 网络 / AI 软件栈路线图", "url": "https://www.nvidia.com/gtc/"},
        {"title": "NVIDIA GTC DC / 秋季 AI 峰会", "month": 10, "role": "公司主场", "detail": "面向主权 AI、企业级与政企算力生态的秋季 GTC 专场", "url": "https://www.nvidia.com/gtc/"},
    ],
    "AMD": [
        {"title": "AMD Advancing AI（数据中心 GPU / EPYC 发布）", "month": 6, "role": "公司主场", "detail": "AMD 年度 AI 旗舰发布会，聚焦 Instinct GPU、ROCm 与云客户合作", "url": "https://www.amd.com/en/corporate/events.html"},
    ],
    "AVGO": [
        {"title": "Broadcom AI Infrastructure & Custom Silicon 投资者/生态活动", "month": 3, "role": "公司主场", "detail": "聚焦 XPU 定制芯片、以太网 AI 交换芯片（Tomahawk/Jericho）与 VMware 进展", "url": "https://investors.broadcom.com/"},
    ],
    "MRVL": [
        {"title": "Marvell AI Era / Accelerated Infrastructure 投资者日", "month": 4, "role": "公司主场", "detail": "聚焦定制 AI ASIC、高速光互连 DSP 与数据中心交换架构路线图", "url": "https://investor.marvell.com/"},
    ],
    "ARM": [
        {"title": "Arm Tech Symposia / Arm Unlocked 开发者峰会", "month": 10, "role": "公司主场", "detail": "展示 Arm Neoverse 数据中心架构、端侧 AI 与 CSS 子系统路线图", "url": "https://www.arm.com/"},
    ],
    "INTC": [
        {"title": "Intel Foundry Direct Connect / Intel Vision", "month": 4, "role": "公司主场", "detail": "聚焦 18A/14A 代工节点、封装产能与企业级 AI 处理器进展", "url": "https://www.intel.com/content/www/us/en/events/overview.html"},
    ],
    "TSM": [
        {"title": "TSMC Technology Symposium（技术论坛）", "month": 4, "role": "公司主场", "detail": "台积电年度核心技术论坛，披露 N2/A16 先进制程与 CoWoS 封装路线图", "url": "https://www.tsmc.com/"},
        {"title": "TSMC OIP Ecosystem Forum（开放创新平台论坛）", "month": 9, "role": "公司主场", "detail": "联合 EDA、IP 与 AI 芯片设计客户发布先进制程与 3DFabric 生态进展", "url": "https://www.tsmc.com/"},
    ],
    "MU": [
        {"title": "Micron AI Memory & HBM 技术/投资者简报会", "month": 5, "role": "公司主场", "detail": "聚焦 HBM3E / HBM4 产能爬坡、良率与数据中心高容量 DRAM 路线图", "url": "https://investors.micron.com/"},
    ],
    "AMAT": [
        {"title": "Applied Materials 先进制程与封装技术研讨会", "month": 7, "role": "公司主场", "detail": "聚焦 GAA 晶体管、背面供电（BPD）与 HBM 异构封装设备需求", "url": "https://ir.appliedmaterials.com/"},
    ],
    "LRCX": [
        {"title": "Lam Research Investor Day / 先进刻蚀与沉积技术更新", "month": 2, "role": "公司主场", "detail": "围绕 3D NAND 升级周期、GAA 与先进封装工艺设备展望", "url": "https://investor.lamresearch.com/"},
    ],
    "KLAC": [
        {"title": "KLA 投资者日 / 半导体量检测技术展望", "month": 6, "role": "公司主场", "detail": "聚焦先进制程良率控制与 HBM/CoWoS 检测强度提升", "url": "https://ir.kla.com/"},
    ],
    "ANET": [
        {"title": "Arista Networks Analyst Day / AI Networking 峰会", "month": 9, "role": "公司主场", "detail": "聚焦 800G/1.6T 超大规模以太网 AI 后端集群与 Ultra Ethernet 进展", "url": "https://investors.arista.com/"},
    ],
    "DELL": [
        {"title": "Dell Technologies World（年度旗舰大会）", "month": 5, "role": "公司主场", "detail": "发布 Dell AI Factory、液冷 AI 服务器与企业级存储架构新品", "url": "https://www.dell.com/en-us/dt/events/delltechnologiesworld/index.htm"},
    ],
    "HPE": [
        {"title": "HPE Discover（年度旗舰大会）", "month": 6, "role": "公司主场", "detail": "发布 HPE Private Cloud AI、超算液冷方案及 Juniper 网络整合进展", "url": "https://www.hpe.com/us/en/discover.html"},
    ],
    "SMCI": [
        {"title": "Supermicro INNOVATE! / 液冷数据中心架构专场", "month": 6, "role": "公司主场", "detail": "展示新一代 GPU 整机柜直液冷（DLC）与数据中心积木化方案", "url": "https://www.supermicro.com/"},
    ],
    "VRT": [
        {"title": "Vertiv Investor Event（AI 液冷与配电架构展望）", "month": 11, "role": "公司主场", "detail": "披露高密机柜液冷（CDU）、高压配电与订单积压及长期利润率目标", "url": "https://investors.vertiv.com/"},
    ],
    "MSFT": [
        {"title": "Microsoft Build（年度开发者大会）", "month": 5, "role": "公司主场", "detail": "发布 Azure AI Foundry、Copilot 平台与 AI Agent 开发者生态重磅更新", "url": "https://build.microsoft.com/"},
        {"title": "Microsoft Ignite（企业级云与 AI 旗舰大会）", "month": 11, "role": "公司主场", "detail": "面向企业 CIO 发布 Azure 算力架构、自研芯片（Maia/Cobalt）与 Copilot 商业化", "url": "https://ignite.microsoft.com/"},
    ],
    "AMZN": [
        {"title": "AWS re:Inforce / AWS Summit（云安全与 AI 峰会）", "month": 6, "role": "公司主场", "detail": "聚焦 AWS Bedrock、企业级 AI 安全与区域云基础设施扩展", "url": "https://aws.amazon.com/events/"},
        {"title": "AWS re:Invent（年度全球云计算旗舰大会）", "month": 12, "role": "公司主场", "detail": "AWS 年度最大发布会，发布 Trainium/Graviton 自研芯片、Bedrock 与云服务新品", "url": "https://reinvent.awsevents.com/"},
    ],
    "GOOGL": [
        {"title": "Google Cloud Next（年度云与 AI 旗舰大会）", "month": 4, "role": "公司主场", "detail": "发布新一代 TPU 算力、Vertex AI、Gemini 企业级方案与大客户案例", "url": "https://cloud.withgoogle.com/next"},
        {"title": "Google I/O（年度开发者大会）", "month": 5, "role": "公司主场", "detail": "发布 Gemini 前沿模型、AI Search 演进与 Android/端侧 AI 生态", "url": "https://io.google/"},
    ],
    "ORCL": [
        {"title": "Oracle AI World / CloudWorld（年度旗舰大会）", "month": 10, "role": "公司主场", "detail": "聚焦 OCI 超大规模 AI 集群、多云数据库合作（AWS/Azure/GCP）与 RPO 展望", "url": "https://www.oracle.com/cloudworld/"},
    ],
    "PLTR": [
        {"title": "Palantir AIPCon（春季 AI 平台客户大会）", "month": 3, "role": "公司主场", "detail": "集中展示商业与国防客户基于 AIP 落地的真实生产案例", "url": "https://www.palantir.com/"},
        {"title": "Palantir AIPCon（秋季 AI 平台客户大会）", "month": 9, "role": "公司主场", "detail": "展示最新 AIP 架构升级与美国商业客户扩张进展", "url": "https://www.palantir.com/"},
    ],
    "NOW": [
        {"title": "ServiceNow Knowledge（年度旗舰大会 & 财务分析日）", "month": 5, "role": "公司主场", "detail": "发布 Now Assist / AI Agents 企业级工作流产品及 Pro Plus 变现进度", "url": "https://www.servicenow.com/events/knowledge.html"},
    ],
    "CRM": [
        {"title": "Salesforce TDX（TrailblazerDX 开发者大会）", "month": 3, "role": "公司主场", "detail": "聚焦 Agentforce 开发者工具、Data Cloud 与企业 AI Agent 编排", "url": "https://www.salesforce.com/"},
        {"title": "Salesforce Dreamforce（年度旗舰大会 & 投资者日）", "month": 9, "role": "公司主场", "detail": "全球最大企业 SaaS 盛会，重点披露 Agentforce 商业化与长期指引", "url": "https://www.salesforce.com/dreamforce/"},
    ],
    "SNOW": [
        {"title": "Snowflake Summit（年度数据与 AI 旗舰大会）", "month": 6, "role": "公司主场", "detail": "发布 Cortex AI、Iceberg 开放数据湖架构及产品消费增速指引", "url": "https://www.snowflake.com/summit/"},
    ],
    "DDOG": [
        {"title": "Datadog DASH（年度用户大会）", "month": 6, "role": "公司主场", "detail": "发布 LLM Observability、云安全与 AI 原生可观测性新产品", "url": "https://www.dashcon.io/"},
    ],
    "MDB": [
        {"title": "MongoDB.local NYC（年度旗舰大会）", "month": 5, "role": "公司主场", "detail": "聚焦 Atlas 向量搜索、AI 应用数据层与企业工作负载迁移", "url": "https://www.mongodb.com/events"},
    ],
    "ESTC": [
        {"title": "ElasticON（年度搜索与 AI 用户大会）", "month": 10, "role": "公司主场", "detail": "聚焦 Elasticsearch 向量检索、RAG 平台与 AI 安全分析", "url": "https://www.elastic.co/elasticon"},
    ],
    "GTLB": [
        {"title": "GitLab Commit / AI DevSecOps 峰会", "month": 6, "role": "公司主场", "detail": "聚焦 GitLab Duo AI 编程助手与自动化 DevSecOps 平台升级", "url": "https://about.gitlab.com/events/"},
    ],
    "PANW": [
        {"title": "Palo Alto Networks Ignite（年度安全旗舰大会）", "month": 10, "role": "公司主场", "detail": "聚焦平台化整合战略、Precision AI 安全与 XSIAM 增长进展", "url": "https://www.paloaltonetworks.com/"},
    ],
    "CRWD": [
        {"title": "CrowdStrike Fal.Con（年度旗舰大会 & 投资者简报会）", "month": 9, "role": "公司主场", "detail": "发布 Charlotte AI、Falcon 平台新模块与长期 ARR 目标更新", "url": "https://www.crowdstrike.com/falcon/"},
    ],
    "ZS": [
        {"title": "Zscaler Zenith Live（年度零信任与 AI 安全峰会）", "month": 6, "role": "公司主场", "detail": "发布 Zero Trust Exchange 与 AI 数据保护及安全分析新品", "url": "https://www.zscaler.com/zenithlive"},
    ],
    "AAPL": [
        {"title": "Apple WWDC（全球开发者大会）", "month": 6, "role": "公司主场", "detail": "发布 Apple Intelligence 端侧 AI、iOS/macOS 升级与自研芯片进展", "url": "https://developer.apple.com/wwdc/"},
        {"title": "Apple 秋季新品发布会（iPhone / 端侧 AI 硬件）", "month": 9, "role": "公司主场", "detail": "发布新一代 iPhone 与 A 系列芯片，决定年度换机周期与端侧 AI 渗透", "url": "https://www.apple.com/apple-events/"},
    ],
    "META": [
        {"title": "Meta LlamaCon（AI 开源模型与开发者大会）", "month": 4, "role": "公司主场", "detail": "聚焦新一代 Llama 模型、AI Agent 工具链与开源生态进展", "url": "https://ai.meta.com/"},
        {"title": "Meta Connect（年度 AI 硬件与元宇宙旗舰大会）", "month": 9, "role": "公司主场", "detail": "扎克伯格主题演讲，发布 AI 智能眼镜、Quest 与 Meta AI 新能力", "url": "https://www.meta.com/connect/"},
    ],
    "QCOM": [
        {"title": "Qualcomm Snapdragon Summit（骁龙峰会）", "month": 10, "role": "公司主场", "detail": "发布新一代旗舰手机、AI PC（Oryon）及车载端侧 AI 芯片", "url": "https://www.qualcomm.com/"},
    ],
    "TSLA": [
        {"title": "Tesla 年度股东大会 / FSD & Robotaxi 进展更新", "month": 6, "role": "公司主场", "detail": "聚焦 FSD 自动驾驶、Cybercab Robotaxi 商业化、Optimus 人形机器人与储能业务", "url": "https://ir.tesla.com/"},
    ],
    "JPM": [
        {"title": "JPMorgan Chase Investor Day（年度投资者日）", "month": 5, "role": "公司主场", "detail": "披露净息差展望、AI 技术投入回报与投行/资管中长期 ROE 目标", "url": "https://www.jpmorganchase.com/ir"},
    ],
    "V": [
        {"title": "Visa Investor Day / 全球支付与 AI 商务创新峰会", "month": 2, "role": "公司主场", "detail": "聚焦跨境支付、AI Agent Commerce 与增值服务增速", "url": "https://investor.visa.com/"},
    ],
    "MA": [
        {"title": "Mastercard Investment Community Meeting", "month": 11, "role": "公司主场", "detail": "披露支付网络增速、AI 反欺诈与数据增值服务长期框架", "url": "https://investor.mastercard.com/"},
    ],
    "GE": [
        {"title": "GE Aerospace Investor Day / 航空发动机展望", "month": 3, "role": "公司主场", "detail": "聚焦 LEAP 发动机交付与维保服务利润率及长期自由现金流指引", "url": "https://www.geaerospace.com/investor-relations"},
    ],
}


# Major industry conferences where multiple AI-universe tickers hold keynotes or major booths/roles.
MAJOR_INDUSTRY_CONFERENCES: list[dict[str, Any]] = [
    {
        "title": "CES（国际消费电子展 — AI 芯片 / 端侧 / 自动驾驶主题演讲）",
        "month": 1,
        "tickers": {"NVDA", "AMD", "INTC", "QCOM", "ARM", "TSLA", "MBLY", "DELL", "SMCI", "MU", "SKHY"},
        "detail": "科技巨头 CEO 密集发表年初主题演讲，发布消费级与边缘 AI 芯片及自动驾驶方案",
        "url": "https://www.ces.tech/",
    },
    {
        "title": "J.P. Morgan Healthcare Conference（全球医疗健康顶级峰会）",
        "month": 1,
        "tickers": {"LLY", "ISRG"},
        "detail": "生物医药与手术机器人龙头发布全年研发管线、GLP-1 产能及装机指引",
        "url": "https://www.jpmorgan.com/about-us/events-conferences/health-care-conference",
    },
    {
        "title": "MWC Barcelona（世界移动通信大会）",
        "month": 3,
        "tickers": {"QCOM", "ARM", "NVDA", "DELL", "HPE", "ANET"},
        "detail": "聚焦 AI-RAN、5G/6G 边缘算力与终端侧 AI 芯片生态",
        "url": "https://www.mwcbarcelona.com/",
    },
    {
        "title": "OFC（全球光通信大会 — 800G/1.6T 光模块与 CPO）",
        "month": 3,
        "tickers": {"COHR", "LITE", "ANET", "AVGO", "MRVL", "NVDA"},
        "detail": "光通信行业年度风向标，重点展示 1.6T 光模块、硅光与共封装光学（CPO）进展",
        "url": "https://www.ofcconference.org/",
    },
    {
        "title": "CERAWeek（全球能源与 AI 电力需求顶级峰会）",
        "month": 3,
        "tickers": {"CEG", "VST", "GEV", "NRG", "BE", "ETN"},
        "detail": "核电、燃气轮机、燃料电池与电网设备巨头讨论数据中心电力负荷与长期 PPA 协议",
        "url": "https://www.ceraweek.com/",
    },
    {
        "title": "Morgan Stanley TMT Conference（科技媒体电信顶级投资年会）",
        "month": 3,
        "tickers": {
            "NVDA", "AMD", "AVGO", "MRVL", "MU", "TSM", "AMAT", "LRCX", "KLAC", "ANET",
            "MSFT", "AMZN", "GOOGL", "META", "ORCL", "PLTR", "NOW", "CRM", "SNOW", "DDOG", "CRWD", "PANW", "ZS",
        },
        "detail": "华尔街关注度最高的春季科技投行年会，高管密集更新季度需求与 AI Capex 节奏",
        "url": "https://www.morganstanley.com/",
    },
    {
        "title": "Data Center World（全球数据中心基础设施峰会）",
        "month": 4,
        "tickers": {"EQIX", "DLR", "VRT", "ETN", "BE", "CEG", "VST", "GEV", "NRG", "SMCI", "DELL"},
        "detail": "聚焦超大规模 AI 数据中心供电、液冷散热、机柜密度与托管容量供给",
        "url": "https://www.datacenterworld.com/",
    },
    {
        "title": "RSA Conference（全球网络安全年度顶级大会）",
        "month": 5,
        "tickers": {"CRWD", "PANW", "ZS", "MSFT", "GOOGL"},
        "detail": "网络安全龙头集中发布 AI 驱动安全运营（AI SOC）与零信任平台新能力",
        "url": "https://www.rsaconference.com/",
    },
    {
        "title": "COMPUTEX Taipei（台北国际电脑展 — AI 供应链与 CEO 演讲）",
        "month": 6,
        "tickers": {"NVDA", "AMD", "INTC", "ARM", "QCOM", "TSM", "SMCI", "DELL", "HPE", "MU", "SKHY", "VRT"},
        "detail": "全球 AI 算力与服务器供应链核心展会，芯片与 ODM 龙头发布新一代机柜与液冷平台",
        "url": "https://www.computextaipei.com.tw/",
    },
    {
        "title": "ASCO（美国临床肿瘤学会年会）/ 全球重磅医药学术大会",
        "month": 6,
        "tickers": {"LLY", "ISRG"},
        "detail": "发布重磅临床数据与医疗机器人手术适应症及临床证据更新",
        "url": "https://www.asco.org/",
    },
    {
        "title": "Paris / Farnborough Airshow（全球顶级航展）",
        "month": 6,
        "tickers": {"GE"},
        "detail": "航空发动机订单签约高峰与窄体/宽体机供应链产能进度披露",
        "url": "https://www.geaerospace.com/",
    },
    {
        "title": "Hot Chips（顶级高性能芯片架构学术与产业峰会）",
        "month": 8,
        "tickers": {"NVDA", "AMD", "INTC", "AVGO", "MRVL", "ARM", "TSM", "QCOM", "MSFT", "GOOGL", "META", "AMZN"},
        "detail": "深度披露下一代 AI 加速器、自研 ASIC、高速互连与先进封装架构细节",
        "url": "https://hotchips.org/",
    },
    {
        "title": "Black Hat USA（全球安全技术峰会）",
        "month": 8,
        "tickers": {"CRWD", "PANW", "ZS", "MSFT"},
        "detail": "前沿攻防与 AI 模型/云工作负载安全产品发布窗口",
        "url": "https://www.blackhat.com/",
    },
    {
        "title": "Goldman Sachs Communacopia + Technology（高盛秋季科技年会）",
        "month": 9,
        "tickers": {
            "NVDA", "AMD", "AVGO", "MRVL", "ARM", "MU", "ANET", "COHR", "LITE",
            "MSFT", "AMZN", "GOOGL", "META", "AAPL", "ORCL", "NOW", "CRM", "SNOW", "DDOG", "MDB", "CRWD", "PANW", "ZS",
        },
        "detail": "秋季最重要的科技投行峰会，CEO/CFO 集中定调下半年与次年 AI 资本开支指引",
        "url": "https://www.goldmansachs.com/",
    },
    {
        "title": "SEMICON West（北美半导体设备与材料年度盛会）",
        "month": 10,
        "tickers": {"AMAT", "LRCX", "KLAC", "TSM", "INTC", "MU", "SKHY", "TER", "WDC", "SNDK"},
        "detail": "半导体设备与测试巨头发布晶圆厂资本开支（WFE）周期与先进封装路线图",
        "url": "https://www.semiconwest.org/",
    },
    {
        "title": "OCP Global Summit（开放计算项目全球峰会）",
        "month": 10,
        "tickers": {"NVDA", "AMD", "AVGO", "MRVL", "ANET", "VRT", "ETN", "SMCI", "DELL", "HPE", "META", "MSFT", "GOOGL", "AMZN", "EQIX", "DLR", "WDC", "SNDK"},
        "detail": "超大规模云厂商与硬件龙头共同定义下一代 AI 机柜供电、液冷与网络开放标准",
        "url": "https://www.opencompute.org/summit/global-summit",
    },
    {
        "title": "Money20/20 USA（全球金融科技与支付顶级大会）",
        "month": 10,
        "tickers": {"V", "MA", "JPM"},
        "detail": "支付网络与头部银行发布跨境结算、实时支付与 AI 金融应用进展",
        "url": "https://us.money2020.com/",
    },
    {
        "title": "KubeCon + CloudNativeCon（云原生与 AI 基础设施大会）",
        "month": 11,
        "tickers": {"DDOG", "MDB", "ESTC", "GTLB", "SNOW", "MSFT", "GOOGL", "AMZN", "ORCL"},
        "detail": "云原生软件与可观测性厂商发布 AI 工作负载编排、向量数据库与安全新品",
        "url": "https://www.cncf.io/kubecon-cloudnativecon-events/",
    },
    {
        "title": "SC（全球超级计算大会 — AI 集群与液冷基础设施）",
        "month": 11,
        "tickers": {"NVDA", "AMD", "INTC", "SMCI", "DELL", "HPE", "VRT", "ANET", "MU", "WDC", "SNDK"},
        "detail": "展示大规模 AI/HPC 集群实测基准、液冷系统与高速存储互连新品",
        "url": "https://supercomputing.org/",
    },
]


def _next_occurrence_ym(target_month: int, ref_date: date) -> tuple[int, int, int]:
    """Return (year, month, months_ahead) for the next upcoming occurrence of target_month."""
    y = ref_date.year
    if target_month < ref_date.month:
        y += 1
    months_ahead = (y - ref_date.year) * 12 + (target_month - ref_date.month)
    return y, target_month, months_ahead


def upcoming_company_conferences(
    ticker: str,
    *,
    ref_date: date | None = None,
    horizon_months: int = 10,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    """Return upcoming flagship company events and major conferences for a ticker.

    Items are ordered chronologically from ``ref_date`` (flagship hosted events
    prioritized ahead of general industry conferences in the same month).
    """
    today = ref_date or date.today()
    sym = str(ticker).upper().strip()
    candidates: list[tuple[int, int, dict[str, Any]]] = []

    for item in COMPANY_FLAGSHIP_EVENTS.get(sym, []):
        y, m, ahead = _next_occurrence_ym(int(item["month"]), today)
        if ahead <= horizon_months:
            candidates.append(
                (
                    ahead,
                    0,  # Priority 0: company-hosted flagship event
                    {
                        "date": f"{y}-{m:02d} (常规窗口)",
                        "sort_date": f"{y}-{m:02d}-15",
                        "title": item["title"],
                        "role": item.get("role") or "公司主场",
                        "detail": f"【{item.get('role') or '公司主场'}】{item['detail']}",
                        "url": item.get("url"),
                    },
                )
            )

    for conf in MAJOR_INDUSTRY_CONFERENCES:
        if sym not in conf["tickers"]:
            continue
        y, m, ahead = _next_occurrence_ym(int(conf["month"]), today)
        if ahead <= horizon_months:
            candidates.append(
                (
                    ahead,
                    1,  # Priority 1: major industry conference with key role
                    {
                        "date": f"{y}-{m:02d} (行业大会)",
                        "sort_date": f"{y}-{m:02d}-20",
                        "title": conf["title"],
                        "role": "核心参会",
                        "detail": f"【核心参会】{conf['detail']}",
                        "url": conf.get("url"),
                    },
                )
            )

    candidates.sort(key=lambda x: (x[0], x[1], x[2]["title"]))
    return [c[2] for c in candidates[:max_items]]
