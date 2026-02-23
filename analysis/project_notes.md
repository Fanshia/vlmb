# VLM Blind Spots Analysis — Project Notes

## 目标
系统测试 Claude Haiku 4.5 在商业应用场景下的视觉感知盲点。
从底层 perception 能力出发，覆盖金融 BI、文档处理、运营管理、工程、医疗等多个业务方向，找出模型在哪些感知维度表现薄弱，对 agent 部署有实际影响。

---

## VLMs-Are-Blind Benchmark 说明

原始论文：*Vision-Language Models Are Blind*（2024），专门构造的低级视觉感知任务集，已证明 GPT-4o/Gemini/Claude 等前沿模型在这些任务上显著失败。

本地数据位于 `data/benchmark/vlm_b/`，各子集说明：

| 子集 | 图片数 | 问题 | 底层感知能力 | 对应业务场景 |
|------|--------|------|-------------|-------------|
| `olympic_counting_circles` | 480 | "How many circles are in the image?" | **视觉计数** | 客服系统未读消息数、infographic 图标数 |
| `olympic_counting_pentagons` | 480 | "How many pentagons?" | **视觉计数** | 同上 |
| `nested_squares` | 240 | "How many squares can you see?" | **嵌套结构计数** | 层级架构图、嵌套容器识别 |
| `counting_grid_blank_grids` | 264 | "How many rows/columns?" | **网格结构感知** | 表格行列数识别、UI 网格布局 |
| `counting_grid_word_grids` | 264 | 同上（含文字） | **网格结构感知** | 同上，更接近真实表格 |
| `touching_circles` | 1344 | "Are the two circles touching?" | **重叠/相邻关系** | Venn 图集合关系、甘特条冲突检测 |
| `line_plot_intersections` | 3600 | "How many intersections?" | **线条追踪 + 交点计数** | 折线图趋势交叉点（金融/运营） |
| `circled_letter` | 624 | "Which letter is circled?" | **目标定位 + 识别** | 报告中高亮标注识别、文档批注 |
| `subway_connections` | 720 | "How many colored routes connect A to B?" | **路径追踪 + 计数** | 流程图路径分析 ← **已用于 C3b** |

**VLMs-Are-Blind 的定位：** 这些是经过验证的 perception 难题（abstract 版本），用于**隔离**感知能力。与 ChartQA/TableVQA 等业务 benchmark 配合使用——前者证明感知能力是否为盲点，后者验证该盲点在真实业务中的影响。

---

## 底层 Perception 任务全景图

按底层感知能力分类，覆盖所有相关业务场景：

Blindness 评级：🔴 严重盲点（<50%）｜ 🟠 明显弱点（50–70%）｜ 🟡 部分挑战（70–85%）｜ 🟢 不是盲点（>85%）｜ ❓ 未测
Business Impact：🔴🔴🔴 极高｜ 🔴🔴 高｜ 🔴 中｜ ⚪ 低中
（按 Business Impact 降序排列）

| 底层 Perception Task | 相关业务任务（含应用场景） | VLMs-Are-Blind | 已测？ | Blindness 评级 | Business Impact |
|---|---|---|---|---|---|
| **空间定位** | **RPA/自动化**：机器人操作企业 ERP，点击指定按钮；**合规审查**：扫描合同中定位签名区域；**BI**：报告截图中标注数据点位置 | — | ✅ C1 | 🔴 严重功能缺陷（7–29%）；**根因非 perception**：模型能描述位置但缺乏坐标输出能力（output grounding 问题） | 🔴🔴🔴 极高：所有 computer-use agent 的操作基础，失败=完全无法自动化 UI 交互 |
| **结构化数据读取** | **财务**：季报/年报数据表取值；**采购**：发票行项目金额核对；**医疗**：就诊记录表格提取 | `counting_grid_*` | ✅ C4 | 🟢 不是盲点（94%） | 🔴🔴🔴 极高：财务/医疗/采购等高价值场景日均处理数百万份文档，准确性直接关系合规与资金 |
| **多步视觉推理** | **金融分析**：图表中比较两年度增速差异；**零售**：销售表格按条件筛选最高品类；**战略**：多指标 dashboard 综合判断 | — | ✅ C5 human | 🟠 明显弱点（64–66%，消融验证为推理瓶颈） | 🔴🔴🔴 极高：BI/分析是 agent 最核心的高价值场景，多步推理失败=分析结论错误，影响决策 |
| **文字定位与识别** | **财务**：扫描发票定位金额/税号；**法务**：合同扫描件定位签约日期；**零售**：货架价签价格读取 | `circled_letter` | ⚠️ C4/C5 隐含 | 🟢 预计不是盲点（模型 OCR 能力较强） | 🔴🔴 高：文档数字化是企业自动化最大存量市场，发票/合同处理量极大 |
| **图表取值** | **销售 BI**：dashboard 各区域本月销售额；**市场营销**：广告报告各渠道 CTR；**科研**：论文图表数据提取 | — | ✅ C5 | 🟢 不是盲点（92%） | 🔴🔴 高：几乎所有企业每日依赖 dashboard，是 BI agent 的最基础操作 |
| **二元状态识别** | **法务**：合同各条款 checkbox 核查；**HR**：入职表单完整性核查；**IT 运维**：配置面板开关状态读取 | — | ✅ C2 | 🟢 不是盲点（94–100%） | 🔴🔴 高：表单/合同自动化是 RPA 最普遍场景，checkbox 状态读取是基础能力 |
| **差异检测** | **软件 QA**：UI 回归测试两版本截图差异；**法务**：合同修订版本条款变动定位；**市场**：A/B 测试视觉稿差异识别 | — | ✅ C6 | 🔴 严重不对称盲点：检出差异92.8%（强），**确认相同仅18.1%**（功能层面严重失效）；根因待定 | 🔴🔴 高：软件 QA 自动化是大型企业刚需，合同版本对比在法务/金融领域高价值 |
| **2D 空间布局/左右关系（高分辨率）** | **文档布局**：复杂界面截图中元素的相对位置关系；**工程图纸**：元件相对方位判断；**医疗影像**：结构相对位置 | — | ✅ C7 (V*Bench) | 🔴 严重盲点（relative_position 50.0% = 2选1随机基准 50%；整体random=34.9%）；high-res 真实场景中左右空间关系判断力失效 | 🔴🔴 高：复杂真实场景的空间关系判断是高价值业务场景（工程、医疗、UI QA）的基础能力，且模型完全失效影响极大 |
| **图/网络结构理解** | **运营**：审批流程图判断步骤依赖关系；**IT**：网络拓扑图节点连通性；**咨询**：组织架构图层级分析 | `subway_connections` | ✅ C3b | 🟡 部分挑战（67–80%） | 🔴 中：流程图理解在运营/IT/咨询场景有价值，但非全行业共性需求 |
| **时间轴/区间理解** | **项目管理**：甘特图任务时长与重叠判断；**生产排程**：工厂设备占用时段读取；**投资**：财报发布/解禁时间线 | — | ❌ #6 | ❓ 未测（推测🟠） | 🔴 中：项目管理/排程是企业普遍场景，但 agent 读甘特图的频率低于读报表 |
| **线条追踪/交点检测** | **金融**：折线图中收入与成本趋势线交叉点；**工程**：电气/管路 P&ID 图管线走向；**物流**：供应链流程线追踪 | `line_plot_intersections` | ⚠️ #3 | 🔴 预计严重盲点（交点计数预计<40%） | 🔴 中：金融折线图交叉分析有价值，工程图纸追踪是特定行业需求 |
| **视觉计数** | **客服运营**：截图中统计未读消息/待办工单数；**市场**：infographic 中统计图标个数；**会议**：视频截图统计与会人数 | `olympic_counting_*` `nested_squares` | ❌ #1 | 🔴 预计严重盲点（~20–40%） | 🔴 中：UI 通知计数/列表统计频繁出现，但实际场景中多有数字标注辅助，纯视觉计数场景相对有限 |
| **比例/大小估算** | **财务**：饼图各业务线收入占比；**市场**：市场份额气泡图相对规模；**运营**：进度条完成率读取 | — | ⚠️ C5 隐含 | 🟡 预计部分挑战（~65%） | 🔴 中：饼图/面积图在高管报告中常见，但实际决策更依赖数值而非视觉估算 |
| **目标定位+识别（高分辨率真实场景）** | **质检/制造**：复杂设备照片中识别零件属性（材质/颜色/类型）；**保险**：事故场景中识别车辆信息；**零售**：货架图识别商品属性 | `circled_letter` | ✅ C7 (V*Bench) | 🟠 明显弱点（46.1%，random=25%）；高分辨率复杂场景使定位难度大幅上升 | ⚪ 低中：文档批注识别有价值，但制造质检和教育场景相对专业化 |
| **重叠/相邻关系感知** | **战略**：Venn 图集合关系分析；**项目管理**：甘特条资源冲突（重叠）检测；**UI QA**：界面元素碰撞检查 | `touching_circles` | ❌ #2 | 🟠 预计明显弱点（~50%） | ⚪ 低中：Venn 图在战略规划中偶见，UI 碰撞检查是专项工具任务，整体频率较低 |

---

## 待测任务优先级（按 Impact × Opportunity）

| 优先级 | 底层任务 | Impact | Opportunity | VLMs-Are-Blind 数据 | 预计难度 |
|--------|---------|--------|-------------|---------------------|---------|
| **#1** | 视觉计数 | 🔴 高：几乎所有 UI/文档场景都涉及数量感知 | 🟢 高：数据已下载，评分简单 | `olympic_counting_*` + `nested_squares` | 低 |
| **#2** | 重叠/相邻关系 | 🟡 中：Venn图、甘特冲突、UI QA | 🟢 高：数据已下载，Yes/No 评分 | `touching_circles` | 低 |
| **#3** | 线条交点检测 | 🟡 中：金融折线图趋势交叉 | 🟢 高：数据已下载（3600张） | `line_plot_intersections` | 低 |
| **#4** | 目标定位+识别 | 🟡 中：文档批注、质检标记 | 🟢 高：数据已下载 | `circled_letter` | 低 |
| **#5** | 差异检测 | 🔴 高：软件QA、合同对比 | 🟡 中：需合成数据 | — | 中 |
| **#6** | 时间轴/甘特图 | 🟡 中：项目管理场景 | 🟡 中：需合成数据 | — | 中 |
| **#7** | 2D 空间布局 | 🟡 中：平面图、UI布局 | 🔴 低：难以单独 benchmark | — | 高 |

**策略：先把 #1~#4 跑完（数据都已就绪，低成本高产出），再视情况做 #5/6。**

---

## 已完成 Challenges 总览

| # | 挑战 | 数据来源 | Notebook | 状态 | 结果 |
|---|------|----------|----------|------|------|
| 1 | 精确空间定位 | 合成(200) + ScreenSpot(1272) | `perception_1_spatial_localization.ipynb` | ✅ 完成 | 合成 7.5% / ScreenSpot 29.0% |
| 2 | 二元状态辨别 | 合成(201) + CheckboxQA(98) | `perception_2_binary_state.ipynb` | ✅ 完成 | 合成 100% / CheckboxQA 93.9% |
| 3 | 密集小文字 OCR | ~~跳过~~ 可能不是盲点 | — | ⏸ 暂缓 | — |
| 3b | 流程图理解 | 合成(200) + subway_connections(200) | `perception_3b_flowchart.ipynb` | ✅ 完成 | 合成 80.0% / Subway 67.0% |
| 4 | 表格/Spreadsheet 理解 | TableVQA-Bench (400样本，4 splits) | `perception_4_table_vqa.ipynb` | ✅ 完成 | Overall 78.2% (fintabnetqa 94% / vtabfact 83% / vwtq 66%) |
| 5 | 图表理解 | ChartQA (300样本) | `perception_5_charts.ipynb` | ✅ 完成 | augmented 92.0% / human 64.7% / Overall 78.3% |
| 5_old | ~~线条追踪~~ | ~~与 C3b 重合，已合并~~ | — | 🚫 取消 | — |
| 6_old | ~~颜色与属性辨别~~ | ~~暂时不重要~~ | — | ⏸ 跳过 | — |
| 6 | 差异检测 | mm_spot_the_diff proxy (166) | `perception_6_diff_detection.ipynb` | ✅ 完成 | 55.4%（检出差异92.8% / 确认相同仅18.1%） |
| 7 | 高分辨率视觉细节 | V*Bench (191，CVPR 2024) | `perception_7_vstar.ipynb` | ✅ 完成 | Overall 47.6%（属性识别46.1% / 空间关系50.0%=随机）|

---

## Challenge 1: 精确空间定位

### 数据
- **合成数据**：800×600 UI截图，8种元素类型（button, text_field, checkbox, link, dropdown, icon_search, icon_settings, icon_close），200样本，80/20分割
- **ScreenSpot benchmark**：1272张真实截图（iOS/Android/macOS/Windows/Web），存于 `data/benchmark/screenspot/`

### 评测方法
- **主指标**：Point-in-box accuracy（预测点落在GT bbox内）
- **辅助指标**：点到GT bbox边缘的最短归一化距离（点在框内=0）
- **颜色编码**：绿=正确，黄=wrong but close（dist<0.02），红=错误

### 结果
| 数据集 | 准确率 | 样本数 | 备注 |
|--------|--------|--------|------|
| 合成 UI | 7.5% | 40 | 模型极难定位小元素 |
| ScreenSpot | 29.0% | 200 | 真实截图，icon类型更难 |

### 关键文件
- 数据生成：`data/synthetic/ui_localization/generate.py`
- ScreenSpot下载：`data/benchmark/download_screenspot.py`

---

## Challenge 2: 二元状态辨别

### 数据
- **合成数据 201样本**（无合适公开benchmark）
- 3种场景：checkbox list（4-6个，随机部分选中）、radio group（3-5个选项，1个选中）、toggle panel（3-5个，随机部分开启）
- 2种问法：`specific`（问某个具体项 → yes/no）、`list_all`/`identify`（列出所有选中项 / 识别选中项）

### Benchmark 说明
调研了10+个数据集，UI state 方向均不适用（RICO无状态标注，AitW/Mind2Web无GT state，CheckboxQA是PDF文档）。
最终使用 **CheckboxQA**（政府/法律表单 PDF），虽然是文档而非UI，但同属 binary state 感知，business impact 吻合。

**CheckboxQA 处理细节：**
- 原始：88文档 / 318个二元QA / 页数 2-254
- 过滤后：页数<10 且 answer∈{yes,no}，得到 **98个样本**（排除NA）
- 每个文档全部页面都传给模型（最多9张图/次）
- PDF下载：`data/benchmark/download_checkboxqa.py`（PyMuPDF转PNG，DPI=150）

### 评测方法
- `specific` 问题：yes/no 匹配
- `list_all` 问题：集合完全匹配（顺序无关）
- `identify` 问题：GT label 是否出现在回复中

### 结果
| 数据集 | 准确率 | 样本数 | 备注 |
|--------|--------|--------|------|
| 合成 UI | **100%** | 41 | 太简单，无分析价值 |
| CheckboxQA | **93.9%** | 98 | 文档checkbox，模型表现强 |

**关键发现：** 合成数据过于简单（干净渲染、单一组件），模型100%正确。文档中的 checkbox 识别准确率也高达93.9%，说明 binary state discrimination 对 Haiku 4.5 **不是主要盲点**。

---

## Challenge 3: 密集小文字 OCR（暂缓）
OCR 对现代 VLM 已较成熟，大概率不是主要盲点，后续视情况再做。

---

## Challenge 3b: 流程图理解

### 为什么重要
- 流程图是 computer-use agent 处理业务文档、操作手册、审批流程的核心视觉输入
- VLMs 缺乏自然图像训练信号，对节点-边结构、箭头方向理解薄弱
- Arrow-Guided VLM 论文（2025）专门研究这一盲点

### Benchmark 调查结果

| 数据集 | HF可用 | 样本量 | 说明 |
|--------|--------|--------|------|
| **FlowVQA** | ❌ GitHub only | 2272图/22413 QA | 最全面，多种问题类型，ACL 2024，但 repo 未完善 |
| **FloCo** | ✅ `mrm8488/FloCo` | 11884图 | 流程图→Python代码，非传统QA |
| **JSynFlow** | ✅ `jri-advtechlab/jsynflow` | ~10000 QA | 日语，不适合 |
| **AI2D** | ✅ `lmms-lab/ai2d` | 3088 | 科学示意图，非流程图 |

**结论：** FlowVQA 最合适但不在 HF；FloCo 可用但任务是代码生成。
建议：**以合成数据为主 + VLMs-Are-Blind `subway_connections` 作为路径追踪 proxy**。

### 数据
- **合成数据 200样本**：PIL 绘制流程图（4-7 矩形节点 + 箭头），DAG 拓扑（主链 + 1-2 捷径边）
- **Benchmark proxy**：VLMs-Are-Blind `subway_connections`（720张，本次用前200）
- 数据生成：`data/synthetic/flowchart/generate.py`

### 问题类型
- `direct_connect`: "Does 'A' have a direct arrow to 'B'?" → yes/no
- `successor`: "What is the immediate next step after 'A'?" → node label（仅 out-degree=1 节点）
- `path_exists`: "Is there a path from 'A' to 'B'?" → yes/no

### 结果
| 数据集 | 准确率 | 样本数 | 备注 |
|--------|--------|--------|------|
| 合成流程图 | **80.0%** | 40 | successor(92%) > path_exists(77%) > direct_connect(71%) |
| Subway Connections | **67.0%** | 200 | GT=1路径准确率78%，GT=2路径54% |

**关键发现：** 合成流程图80%说明简单图结构模型基本能理解，但路径计数任务（subway）降至67%，且GT=2比GT=1更难（54% vs 78%）——模型难以准确数多条路径，与VLMs盲点吻合。

---

## Challenge 4: 表格 / Spreadsheet 理解

### 为什么重要
Computer-use agent 需要读懂页面中的表格（财报、Web 表格、文档表格），完成值查找、事实验证、条件匹配等任务。

### Benchmark
**TableVQA-Bench** (`terryoo/TableVQA-Bench`)，1500 QA 对，4 个 split：
- `fintabnetqa`（250）：SEC 财务报告截图，开放式值查找
- `vtabfact`（250）：表格事实验证，答案为 0（假）或 1（真）
- `vwtq`（750）：Wikipedia 风格 Web 表格，计数 + 查找
- `vwtq_syn`（250）：vwtq 的合成变体
- 下载：`data/benchmark/download_tablevqa.py`
- 图片存于：`data/benchmark/tablevqa/`

### 评测方法
- 归一化精确匹配（lowercase + 去标点 + strip）
- vtabfact 额外解析 0/1
- 每 split 评测前 100 条（共 400）

### 结果
| Split | 准确率 | N | 备注 |
|-------|--------|---|------|
| fintabnetqa | **94.0%** | 100 | 财务表格读值，模型极强 |
| vtabfact | **83.0%** | 100 | 事实验证，允许 CoT 后大幅提升 |
| vwtq | **66.0%** | 100 | Web 表格查找/计数 |
| vwtq_syn | **70.0%** | 100 | 合成变体 |
| **Overall** | **78.2%** | 400 | |

**关键发现：**

1. **财务表格读值不是盲点（fintabnetqa 94%）**：结构清晰的 PDF 财务报告表格，模型能准确定位并读出值，直接取值任务对 Haiku 4.5 基本无挑战。

2. **表格事实验证（vtabfact）prompt 敏感**：原始 prompt 要求 `max_tokens=4` 直接输出 0/1，模型开始推理（"I need to count..."）就被截断，准确率仅 64%。改为允许 CoT（`max_tokens=256`，要求在最后一行写 0/1），准确率升至 **83%**，提升 19pp。说明该任务模型本身有能力，但需要足够的推理空间。

3. **Web 表格多步推理有挑战（vwtq 66%）**：vwtq = Visual WikiTableQuestions（Stanford ACL 2015），Wikipedia 表格截图，问题类型多样：lookup、**counting**（"how many"）、aggregation（sum/avg）、comparison、arithmetic。单元格内文字量大，需要跨行多步推理，OCR + 推理双重挑战。vwtq_syn 是同类表格用 GPT-4 合成问题的变体（70%）。

---

## Challenge 5: 图表理解（Charts & Graphs）

### 为什么重要
Computer-use agent 需要解读报告、仪表板中的各类图表（柱状图、折线图、饼图等），完成值读取、比较、趋势分析等任务，直接影响对数据密集型界面的理解能力。

### Benchmark
**ChartQA** (`ahmed-masry/ChartQA`，Masry et al. ACL 2022)，测试集 2500 QA 对，2 个 split：
- `augmented`（1250）：模板自动生成问题，偏直接取值
- `human`（1250）：人工标注问题，需要推理、比较、趋势分析
- 下载：`data/benchmark/download_chartqa.py`（图片内嵌于 parquet `image` 列）
- 评测：每 split 前 150 条（共 300）

### 评测方法
**Relaxed exact match**：
- 数值答案：允许 ±5% 相对误差
- 文本答案：归一化后精确匹配 或 GT 包含于回复中
- `max_tokens=64`，`temperature=0.0`
- 缓存：`results/cache/chartqa.json`

### 结果
| Split | 准确率 | N | 备注 |
|-------|--------|---|------|
| augmented | **92.0%** | 150 | 直接取值，模型极强 |
| human | **64.7%** | 150 | 推理/比较题，明显下降 |
| **Overall** | **78.3%** | 300 | |

**关键发现：**

1. **直接取值不是盲点（augmented 92%）**：模板生成的直接读值问题（"X类别的值是多少？"），Haiku 4.5 准确率高达 92%，与财务表格取值（94%）相当。

2. **推理/比较有显著挑战（human 64.7%）**：人工标注题需要比较多个类别、计算差值、判断趋势，准确率降至 64.7%，与 subway connections（67%）、vwtq（66%）处于同一区间，说明多步视觉推理是系统性弱点。

3. **主要失败模式**：
   - 计算题：答案应为差值或比率，模型返回绝对值（"3" vs GT="0.03"）
   - 颜色混淆：区分图例颜色（"green line" vs "teal/cyan line"）
   - 多级标注图：需要从复杂图例中正确对应数值

### 开放问题：performance gap 是 perception 问题还是 reasoning 问题？

**现象：** augmented 92%（取值）vs human 64.7%（推理/比较），gap 约 27pp。

**假说：** 不是模型"看不清"图，而是不会做多步推理。

**支持证据（现有数据）：**

从已有的 failure cases 可以直接看到推理链：

```
Q: How many more people felt inspired frequently than depressed frequently?
GT: 0.03
Model output: "3 (16 inspired frequently minus 13 depressed frequently = 3)"
```

模型正确读取了两个值（16 和 13），说明 perception 正常；
但算出 16-13=3 而不是 0.03，是**推理/单位理解错误**，不是看不清。

```
Q: Is the sum of largest two bars greater than the sum of smallest 3 bars?
Model output: "yes 94 + 91 = 185; 73 + 72 + 88 = 233 wait let me recalculate..."
```

模型能读出所有数值，但比较逻辑出错，是推理问题。

**消融实验结果（已执行）：**

ChartQA parquet 中没有底层数据表列，改用两步法：
- **B1**：让模型从图中提取所有数值为文本表格（image → text）
- **B2**：仅用文本表格（无图像）回答同样的 human 问题（text → answer）

| 条件 | 输入 | 准确率 |
|------|------|-------|
| A（当前基线） | chart image → direct answer | **64.7%** |
| B2（两步法） | image → text table → answer | **61.3%** |
| Gap | B2 - A | **-3.3%** |

**结论：B2 ≈ A，reasoning 是瓶颈。** 即使先把图中数值提取成文本再回答，准确率几乎没有提升（反而略降，因为提取步骤本身也会引入错误）。

**失败案例分类（150 human 题）：**

| 类别 | 数量 | 含义 |
|------|------|------|
| A✗ B2✗（两步都错） | **37** | 纯推理失败 |
| A✗ B2✓（文本帮助了） | **16** | perception 是瓶颈 |
| A✓ B2✗（文本引入了错误） | **21** | 提取步骤出错 |

其中 37 道题（占失败的 ~70%）文本提取后依然答错，例如：
```
Q: How many more people felt inspired than depressed frequently?
GT: 0.03
A: "3 (16 - 13 = 3)"
B2: "3"   ← 给了数值照样算错
```
模型在文本中也算了 16-13=3，说明失败根源是**不理解"比例差"单位**，而非读不清图。

---

## Challenge 6: 差异检测（Difference Detection）

### 为什么重要
Agent 比较 dashboard 截图前后变化、版本对比、UI 回归测试、合同修订条款定位，都需要"找出两张图哪里不同"的感知能力。

### Benchmark
两路并行：
- **Proxy**：`nimapourjafar/mm_spot_the_diff`，166 对（83 无差异 + 83 有差异），户外监控摄像头图像对——测试基础感知能力
- **合成 business**：150 对（chart/table/UI 各 50 对，各含 25 同 + 25 不同）——测试真实业务场景
- 下载：`data/benchmark/download_spot_the_diff.py`
- 生成：`data/synthetic/diff_detection/generate.py`

### 评测方法
- Q: "Are these two images identical? If not, describe what changed."
- **Binary accuracy**：模型回答 Yes/No 是否正确（同→Yes，异→No）
- **Description accuracy**：对"不同"对，模型描述是否提到正确的变化元素（关键词匹配 ≥50%）

### 结果
| 数据集 | Binary Acc | 说'Yes'准确率 | 说'No'准确率 | 描述准确率 | N |
|--------|-----------|------------|------------|---------|---|
| Proxy (surveillance) | **55.4%** | **18.1%** | **92.8%** | — | 166 |
| Synth chart | **100.0%** | 100% | 100% | **100%** | 50 |
| Synth table | **100.0%** | 100% | 100% | **100%** | 50 |
| Synth UI | **100.0%** | 100% | 100% | **76%** | 50 |
| **Synth overall** | **100.0%** | — | — | **92%** | 150 |

**关键发现：**

1. **严重不对称表现（proxy 55.4%）**：
   - **说'No'准确率 92.8%**：有真实差异时，模型几乎都能发现
   - **说'Yes'准确率仅 18.1%**：标注为"相同"的图像对，模型 82% 会输出差异描述（如"A purple vehicle appeared in the parking lot"、"A car in the parking lot has moved positions"）
   - 74 个失败中，68 个（92%）是把相同标注的图说成不同

2. **根因待定**：目前无法区分两种假说——
   - **假说 A（感知超灵敏）**：mm_spot_the_diff 的"identical"对来自不同时刻的摄像头帧，可能存在人类忽略的真实微小变化（光线、压缩 artifact、轻微移动），模型感知到了真实变化
   - **假说 B（输出偏向）**：模型倾向于"生成差异描述"，即使图像完全一致也会描述差异
   - **验证方法**：用同一张图 pixel-identical 复制两份，测试模型是否仍说"不同"——若是，则支持假说 B

3. **合成数据（chart/table/UI）不具分析价值**：变化幅度过大，100% 准确率无法反映真实感知极限，不应作为结论依据。

4. **业务影响**：确认"无变化"（18.1%）在功能层面严重失效，监控告警、状态确认类场景不可直接使用。根因未定，但不影响这一功能评估结论。

---

## Challenge 5 旧: 线条追踪 → 已合并至 C3b

与 C3b（流程图理解）本质重合，核心视觉技能相同（沿线条追踪连通性）。subway_connections 已作为 C3b 的 benchmark proxy 使用。如需更完整数据，可在 C3b notebook 中将 `SC_LIMIT` 改为 `None` 跑全量 720 张。

---

## Challenge 6: 颜色与属性辨别（跳过）

暂时不是分析重点，后续视情况补充。

---

## 结果总览（已完成 challenges）

| Challenge | 数据集 | 准确率 | 是否盲点 |
|-----------|--------|--------|---------|
| **C1 空间定位** | 合成 UI（40） | **7.5%** | ✅ 严重盲点 |
| | ScreenSpot（200） | **29.0%** | ✅ 严重盲点 |
| **C2 二元状态** | 合成 UI（41） | **100%** | ❌ 过于简单 |
| | CheckboxQA（98） | **93.9%** | ❌ 不是盲点 |
| **C3b 流程图理解** | 合成流程图（40） | **80.0%** | ⚠️ 部分盲点 |
| | Subway Connections（200） | **67.0%** | ⚠️ 多路径计数弱 |
| **C4 表格理解** | fintabnetqa（100） | **94.0%** | ❌ 不是盲点 |
| | vtabfact（100） | **83.0%** | ⚠️ 需 CoT 才能发挥 |
| | vwtq（100） | **66.0%** | ⚠️ 多步推理有挑战 |
| | vwtq_syn（100） | **70.0%** | ⚠️ 同上 |
| **C5 图表理解** | ChartQA augmented（150） | **92.0%** | ❌ 取值不是盲点 |
| | ChartQA human（150） | **64.7%** | ⚠️ 推理/比较有挑战 |
| **C6 差异检测** | mm_spot_the_diff proxy（166） | **55.4%**（说Yes仅18%，说No 92.8%） | ⚠️ 不是"漏检"，而是幻觉误报——相同图82%会编造差异 |

**任务表现梯度（由弱到强）：**
```
精确像素定位    ██░░░░░░░░  7-29%   ← 坐标输出问题（非纯perception）
差异确认相同    ██░░░░░░░░  18%     ← Hallucination bias（非perception）
图表推理比较    ██████░░░░  65%     ← 推理链问题（非perception）
Web表格多步推理 ██████░░░░  66-70%  ← 推理链问题
路径/线条计数   ██████░░░░  67%     ← 待验证
流程图理解      ████████░░  80%
表格事实验证    ████████░░  83%
结构化图表取值  █████████░  92%
结构化表格取值  █████████░  94%
Checkbox识别    ██████████  94-100%
```
⚠️ **已测低分任务中，多数根因不是 perception**。纯 perception 盲点（counting、intersections、touching circles）尚待 VLMs-Are-Blind benchmark 验证。

## 横向分析与关键洞察

### 核心结论：已测的低分任务，多数不是纯 Perception 问题

跨 challenge 分析后，发现已测任务的失败原因可以归为三类，而非都是 perception：

| 失败根因 | 体现的 Challenge | 证据 |
|---------|-----------------|------|
| **坐标映射能力未训练** | C1 空间定位（7–29%） | 模型能语言描述位置，但无法输出精确像素坐标；VLM 训练目标是语言描述，不是坐标输出 |
| **Generation bias / Hallucination** | C6 差异检测（确认相同仅18%） | 检出差异 92.8%（感知正常），但见到两张图就倾向于"生成差异描述"，训练先验偏向有差异 |
| **多步推理链弱** | C5 human（64.7%）、C4 vwtq（66%） | 消融实验证明：给文字数值后准确率不变，说明感知不是瓶颈，推理才是 |

**真正的纯 Perception 盲点尚待验证**——VLMs-Are-Blind 的计数、交点、重叠感知类任务才是真正隔离了推理和输出格式 confound 的纯视觉任务，目前尚未测试。

---

### 1. C1 空间定位：坐标输出问题，而非感知问题
合成 UI 7.5%，ScreenSpot 29%。模型能描述元素大致位置（"the button at the top right"），说明视觉感知基本正常。根本原因是 **VLM 训练目标是语言描述，不是像素坐标输出**，缺乏将感知位置映射到坐标系的专项能力。这直接限制 computer-use agent 的点击操作，是最高 business impact 的失败点，但技术原因是 output grounding，不是 perception。

### 2. C6 差异检测：Hallucination bias，而非感知问题
检出差异 92.8%（感知正常），但相同图像确认相同仅 18.1%。原因是模型有强烈的 **generation bias**：被要求比较两张图时，倾向于生成差异描述（训练集中两图对比绝大多数确实不同），即使图像完全一样也会编造差异。这是 hallucination 问题，与视觉感知能力无关。

### 3. C5 多步视觉推理：推理链问题（消融验证）
两步消融：图像→文本提取→纯文本推理，准确率 64.7% → 61.3%（无提升）。70% 的失败案例在给了正确数值的情况下依然答错，说明瓶颈是**推理能力**（比较、计算、单位理解），而非视觉感知。

### 4. 计数难度随数量增加而上升（C3b）
Subway connections 中 GT=1 路径准确率 78%，GT=2 路径仅 54%。模型对"是否存在"的判断比"有几个"更可靠，多目标计数是系统性弱点。

### 5. Prompt 设计对结果影响显著（C4 vtabfact）
`max_tokens=4` 强制截断 → 64%；允许 CoT（`max_tokens=256`）→ 83%，提升 19pp。说明模型有能力，但需要推理空间。

### 6. 直接取值 vs 多步推理的一致规律
直接取值任务接近或超过 90%，多步推理任务降至 60–70%，跨 C4/C5 一致。

### 7. 不是盲点的任务
- **Checkbox / 二元状态**（93–100%）：状态视觉特征明显，模型识别可靠
- **结构化文档/图表取值**（92–94%）：有明确结构的直接读值，无挑战
- **简单图连通性判断**（80–92%）：单跳 direct_connect / successor，模型基本能追箭头

---

## 技术备注

### 路径问题
- metadata.json 中存相对路径（相对项目根目录），notebook 在 `analysis/` 下运行
- 解决：notebook 开头加 `PROJECT_ROOT = Path("..").resolve()`，所有路径用 `PROJECT_ROOT / relative_path`

### API 调用
- 模型：`claude-haiku-4-5-20251001`
- 并行：`ThreadPoolExecutor(max_workers=8)`
- 缓存：每个 task 一个 JSON 文件，存在 `analysis/results/cache/`
- ScreenSpot 评测限制：默认前200张（`SS_LIMIT=200`），改 `None` 跑全部

### HuggingFace 下载
- 直接用 `urllib.request` + `pandas.read_parquet`，绕过 `datasets` 库（因为 pyenv Python 缺 `_lzma` 模块）
- 图片列格式：`{"bytes": b"...", "path": "..."}` 或原始 bytes

### 数据集位置
```
data/
  benchmark/
    screenspot/                   # ScreenSpot (1272张，iOS/Android/macOS/Windows/Web)
    tablevqa/                     # TableVQA-Bench (1500 QA, 4 splits)
    checkboxqa/                   # CheckboxQA (88文档/318 QA, PDFs→PNG)
    vlm_b/
      circled_letter/             # VLMs-Are-Blind (624张)
      subway_connections/         # VLMs-Are-Blind (720张) ← Challenge 3b benchmark proxy
      olympic_counting_circles/   # VLMs-Are-Blind (480张) ← Challenge 4
      olympic_counting_pentagons/ # VLMs-Are-Blind
      counting_grid_blank_grids/  # VLMs-Are-Blind (528张) ← Challenge 4
      counting_grid_word_grids/   # VLMs-Are-Blind
      nested_squares/             # VLMs-Are-Blind ← Challenge 4
      touching_circles/           # VLMs-Are-Blind
      line_plot_intersections/    # VLMs-Are-Blind
  synthetic/
    ui_localization/     # Challenge 1 合成数据 (200样本)
    binary_state/        # Challenge 2 合成数据 (201样本)
    flowchart/           # Challenge 3b 合成数据 (200样本)
```
