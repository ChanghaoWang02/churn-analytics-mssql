# 智能数据分析与用户流失预测系统（MSSQL 版）

一个面向电商场景的端到端 MVP：以 **Microsoft SQL Server** 为数据底座，覆盖「行为数据建模 → T-SQL 特征工程 → 统计检验与多模型对比 → 可解释机器学习 → FastAPI 在线预测 → Text-to-SQL 智能问数 → Streamlit 可视化看板」的完整闭环。

> 项目定位：用于 GitHub 开源作品集与数据工程 / 数据科学实践展示。默认使用内置的模拟电商数据与 Mock 问数模式，**不配置任何 API Key 也能完整演示**；配置 OpenAI 兼容接口后自动升级为真实 LLM Text-to-SQL。

> **Data Note（数据说明）**：仓库内全部数据由 `src/generate_data.py` 在固定随机种子（默认 `42`）下**合成生成**——约 **5,000 名电商用户 / 约 4.2 万条行为事件**（本次实跑为 42,368 条），流失率约 22.8%。数据仅用于端到端统计建模（假设检验、5 折分层交叉验证、SHAP）与工程链路（SQL Server → FastAPI → Streamlit）的可复现验证，**不含任何真实用户或业务数据**，模型指标不代表真实线上效果。

---

## 1. 项目介绍与 GitHub 描述

**一句话描述**

> 基于 SQL Server + Python 构建智能数据分析与用户流失预测系统：使用 CTE / 窗口函数在库内完成 RFM 特征工程，通过 5 折分层交叉验证对比 Logistic Regression、Random Forest、LightGBM，并结合 SHAP 可解释性与安全的 Text-to-SQL 问数助手，以 FastAPI + Streamlit 交付在线预测与可视化看板。

**项目亮点**

- 设计并实现基于 **SQL Server（T-SQL）** 的用户流失分析与预测系统，使用 CTE、`DATEDIFF`、`NTILE` 等窗口函数构建用户级 RFM 特征宽表视图，统一离线训练与在线推理口径。
- 构建 **5 折分层交叉验证** 的模型评估流水线，对比 Logistic Regression / Random Forest / LightGBM 三类模型，输出 ROC-AUC、PR-AUC、F1、Precision、Recall 等指标；结合 Welch t 检验与卡方检验完成特征统计显著性验证。
- 引入 **SHAP** 做全局特征重要性与单样本 Top3 归因，通过 **FastAPI** 暴露预测与问数接口，以 **Streamlit + Plotly** 构建三页签交互看板。
- 实现 **安全只读 SQL 网关**：仅允许单条 `SELECT` / `WITH` 查询，正则 + 词法双重校验拦截写操作与 DDL，自动注入 / 收紧 `TOP` 行数上限，保障 Text-to-SQL 在只读场景下可控执行。

---

## 2. 核心亮点

| 模块 | 亮点 |
| --- | --- |
| 数据库层 | 严格 T-SQL 方言（`TOP`、`DATEADD`、`DATEDIFF`、`DATETIME2(0)`、`NTILE`），`dbo.users` / `dbo.user_events` 覆盖索引，幂等建表与建视图脚本 |
| 特征工程 | `dbo.vw_user_rfm_features` 统一训练与推理特征口径，快照时间取自事件表最大时间，避免指标漂移；`churn_label` 不参与任何特征计算 |
| 数据科学 | Welch t 检验 + 卡方检验；`StratifiedKFold` 5 折交叉验证；三模型共享同一套预处理管线；ROC-AUC / PR-AUC / F1 / Precision / Recall 全量对比 |
| 可解释性 | 全局 SHAP 特征重要性图、beeswarm 图、单样本归因 JSON，在线预测返回 SHAP Top3 风险因子 |
| LLM / Agent | OpenAI 兼容接口（可接 DeepSeek / OpenAI 等）；注入 T-SQL Schema 与业务规则；生成 SQL 经过方言检查与只读安全校验后执行；未配置 Key 自动降级为 Mock 规则演示模式 |
| 工程化 | Pydantic v2 请求校验、API Key 可选鉴权、统一错误结构、模型懒加载与健康检查、可复现随机种子、纯逻辑单元测试 |
| 可视化 | Streamlit 三页签：业务概览与 EDA、单用户实时流失预测（含 What-if 与 SHAP 图）、智能问数对话 |

---

## 3. 技术栈

- **数据库**：Microsoft SQL Server（T-SQL），`sqlalchemy` + `pyodbc`（`ODBC Driver 18 for SQL Server`），`.env` 配置
- **数据科学**：Python、Pandas、NumPy、SciPy（假设检验）、Scikit-learn、LightGBM、SHAP、Joblib、Matplotlib
- **LLM / Agent**：OpenAI 兼容 Chat Completions 接口（`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`），未配置时 Mock 模式
- **后端 API**：FastAPI + Pydantic v2 + Uvicorn
- **前端看板**：Streamlit + Plotly + Requests
- **测试**：`unittest` / `pytest`、`httpx`、`ruff`

---

## 4. 系统架构

```mermaid
flowchart LR
    subgraph Data["数据层 · SQL Server"]
        T1["dbo.users<br/>用户维表 + 流失标签"]
        T2["dbo.user_events<br/>用户行为事件"]
        V["dbo.vw_user_rfm_features<br/>CTE + NTILE 的 RFM 特征视图"]
        T1 --> V
        T2 --> V
    end

    subgraph DS["数据科学层 · Python"]
        G["generate_data.py<br/>模拟数据生成与批量导入"]
        TR["train_model.py<br/>EDA · 假设检验 · 5 折 CV"]
        M["artifacts/model.joblib<br/>metrics.json · SHAP 图"]
        G --> T1
        G --> T2
        V --> TR
        TR --> M
    end

    subgraph API["服务层 · FastAPI"]
        H["GET /health"]
        O["GET /overview"]
        P["POST /predict<br/>概率 + SHAP Top3"]
        C["POST /chat_sql<br/>Text-to-SQL 问数"]
        DB["db.py<br/>只读 SQL 安全网关"]
        TTS["text_to_sql.py<br/>LLM / Mock"]
        C --> TTS --> DB
        O --> DB
    end

    subgraph UI["展示层 · Streamlit"]
        D1["Tab 1 业务概览与 EDA"]
        D2["Tab 2 单用户实时预测"]
        D3["Tab 3 智能问数助手"]
    end

    LLM["OpenAI 兼容 LLM<br/>可选 · 未配置走 Mock"] -.-> TTS
    M --> P
    V --> P
    DB --> V
    API --> UI
```

**请求链路**

1. 离线：`init_db` 建库建表建视图 → `generate_data` 写入模拟用户与约 5 万条事件 → `train_model` 从特征视图读数、评估并保存模型与 SHAP 产物。
2. 在线预测：Streamlit / 调用方 → `POST /predict` → 读取用户特征 → 模型推理 → SHAP 归因 → 返回概率与 Top3 因子。
3. 智能问数：Streamlit / 调用方 → `POST /chat_sql` →（LLM 或 Mock）生成 T-SQL → 方言检查 → 只读安全网关校验并收紧 `TOP` → 执行 → 摘要总结。

---

## 5. 目录结构

```text
churn-analytics-mssql/
├── .env.example                     # 环境变量示例（复制为 .env）
├── .gitignore
├── requirements.txt                 # 运行依赖
├── requirements-dev.txt             # 开发 / 测试依赖
├── README.md
├── .streamlit/
│   └── config.toml                  # Streamlit 主题配置
├── sql/
│   ├── 00_create_database.sql       # 幂等创建数据库（可选）
│   ├── 01_schema_and_indexes.sql    # 建表 dbo.users / dbo.user_events 及覆盖索引
│   └── 02_feature_views.sql         # CTE + DATEDIFF + NTILE 创建 dbo.vw_user_rfm_features
├── src/
│   ├── __init__.py
│   ├── config.py                    # 读取 .env 配置，构造 ODBC 连接串
│   ├── schema.py                    # 表 / 视图 / 特征列 / 中文标签的统一元数据
│   ├── db.py                        # SQLAlchemy 连接池 + 只读 SQL 安全校验
│   ├── init_db.py                   # 一键初始化数据库、表、索引、视图
│   ├── generate_data.py             # 生成 5000 用户 / 约 5 万条行为事件并批量导入
│   ├── modeling.py                  # 预处理管线、模型、SHAP 解释与推理辅助
│   ├── train_model.py               # EDA / 假设检验 / 5 折 CV / 模型对比 / 产物输出
│   └── text_to_sql.py               # Schema 注入 → 生成 T-SQL → 安全执行 → 自然语言总结
├── api/
│   ├── __init__.py
│   └── main.py                      # FastAPI：/health、/overview、/predict、/chat_sql
├── app/
│   ├── __init__.py
│   └── dashboard.py                 # Streamlit 三页签看板
├── artifacts/                       # 训练产物（model.joblib、metrics.json、SHAP 图等）
├── docs/
│   └── images/                      # README 截图存放目录（01_overview / 02_predict_shap / 03_text_to_sql）
└── tests/                           # 纯逻辑单元测试（不依赖数据库与第三方 ML 库）
```

---

## 6. 数据模型与特征口径

### 6.1 表与视图

| 对象 | 类型 | 说明 |
| --- | --- | --- |
| `dbo.users` | 表 | 用户维表：`user_id`、`signup_date`、`age`、`gender`、`city`、`acquisition_channel`、`membership_tier`、`churn_label`（BIT）、`churn_date` |
| `dbo.user_events` | 表 | 行为事件表：`event_id`（自增主键）、`user_id`、`event_time DATETIME2(0)`、`event_type`、`product_category`、`device_type`、`session_id`、`quantity`、`amount` |
| `dbo.vw_user_rfm_features` | 视图 | 用户级 RFM 特征宽表，训练、推理、问数共用 |

事件类型共 7 类：`view`（浏览）、`search`（搜索）、`add_to_cart`（加购）、`purchase`（购买）、`favorite`（收藏）、`coupon_click`（优惠券点击）、`support_ticket`（客服工单）。

### 6.2 特征视图口径

- **观测快照**：`snapshot_ts = MAX(event_time)`（全表最大事件时间），避免依赖当前时钟导致口径漂移。
- **R / F / M**：`recency_days`（距最近一次行为天数）、`frequency`（购买次数）、`monetary`（累计消费金额），并用 `NTILE(5)` 得到 `r_score` / `f_score` / `m_score`（1~5 分，5 分最优）。
- **行为特征**：`total_events`、`total_sessions`、`active_days`、`distinct_categories`、`total_quantity`、`view_cnt`、`search_cnt`、`cart_add_cnt`、`favorite_cnt`、`coupon_click_cnt`、`support_ticket_cnt`、`mobile_events`、`weekend_events` 等。
- **时间窗口**：`events_7d`、`events_30d`、`purchases_30d`、`monetary_30d` 等均相对 `snapshot_ts` 通过 `DATEADD` / `DATEDIFF` 计算。
- **RFM 客群**：`rfm_segment` 按 R / F / M 分数组合映射为可读客群标签。

### 6.3 防数据泄漏原则

- `churn_label`、`churn_date`、`user_id`、`signup_date`、`snapshot_ts`、`last_event_time`、`last_purchase_time` 均为**非特征列**，训练时统一剔除。
- `churn_label` 仅作为监督学习标签，不参与任何特征计算；`churn_date` 不进入视图特征。
- 所有预处理（缺失值填充、标准化、独热编码）都封装在 `sklearn.pipeline.Pipeline` 中，**每一折只在训练集上 `fit`**，再对验证集 `transform`，避免交叉验证泄漏。
- 数据生成阶段通过潜在流失倾向影响行为活跃度与最近活跃时间，使特征对标签具有可学习的统计信号，同时保留一定噪声，避免「完美可分」的失真数据。

---

## 7. 快速开始

### 7.1 环境要求

| 组件 | 要求 |
| --- | --- |
| 操作系统 | Windows 10/11、Linux、macOS 均可 |
| Python | **推荐 3.11**（LightGBM / SHAP / SciPy 等对 3.11 的预编译 wheel 最完整） |
| SQL Server | SQL Server 2019 / 2022（Express 版即可），开启 TCP/IP 与 SQL 身份验证（或 Windows 集成认证） |
| ODBC 驱动 | **ODBC Driver 18 for SQL Server**（推荐，见 7.3 安装与验证；若本机已安装 Driver 17，也可通过 `.env` 的 `DB_DRIVER` 直接兼容） |
| 网络 | 首次安装依赖需要访问 PyPI；使用真实 LLM 时需要访问对应 API 域名 |

> 说明：项目代码同时兼容更高版本 Python，但部分科学计算 / 机器学习依赖在过新的 Python 版本上可能暂无预编译 wheel。**如遇安装失败，请优先改用 Python 3.11 创建虚拟环境。**

### 7.2 按顺序执行的完整命令（PowerShell）

```powershell
# 0) 进入项目目录
cd churn-analytics-mssql   # 替换为你本地的实际路径

# 1) 创建并激活虚拟环境（推荐 Python 3.11）
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 2) 准备环境变量
Copy-Item .env.example .env
#    然后编辑 .env：至少填写 DB_SERVER / DB_NAME / DB_USER / DB_PASSWORD / DB_DRIVER

# 3) 初始化数据库：创建数据库（如不存在）→ 执行 schema / 索引 → 创建特征视图
python -m src.init_db
#    如果数据库已由 DBA 建好，可改为：
#    python -m src.init_db --skip-create-database

# 4) 生成模拟数据并批量导入（默认 5000 用户、约 5 万条事件）
python -m src.generate_data --truncate

# 5) 训练模型：EDA → 假设检验 → 5 折分层交叉验证 → SHAP → 保存 artifacts
python -m src.train_model

# 6) 终端 1：启动 FastAPI 后端
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 7) 终端 2：启动 Streamlit 看板
streamlit run app\dashboard.py

# 8)（可选）运行测试
python -m unittest discover -s tests -v
```

启动后访问：

- Streamlit 看板：<http://localhost:8501>
- FastAPI Swagger 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

> 第 6、7 步需要同时运行两个终端，且都先激活同一个虚拟环境。看板通过 `API_BASE_URL`（默认 `http://127.0.0.1:8000`）访问后端，不直接连接数据库。

### 7.3 安装并验证 ODBC Driver 18（或复用 Driver 17）

**Windows（管理员 PowerShell，winget 示例）**

```powershell
winget install Microsoft.ODBCDriver18forSQLServer
```

也可以从微软官网下载 `msodbcsql18` 安装包。安装完成后验证：

```powershell
Get-OdbcDriver -Name "ODBC Driver 18 for SQL Server" | Select-Object Name, Platform
```

**Ubuntu / Debian（参考，需按微软官方文档添加软件源）**

```bash
# 以微软官方仓库为准，安装 msodbcsql18 与 unixodbc-dev
odbcinst -q -d -n "ODBC Driver 18 for SQL Server"
```

若本机只有 Driver 17，可以选择安装 Driver 18，或临时把 `.env` 中 `DB_DRIVER` 改为实际驱动名（例如 `ODBC Driver 17 for SQL Server`）用于本地调试；**提交到 GitHub 的 `.env.example` 与 README 默认仍使用 Driver 18**。

### 7.4 SQL Server 与 TLS 排查

| 现象 | 排查方向 |
| --- | --- |
| `Can't open lib 'ODBC Driver 18 for SQL Server'` | 未安装 Driver 18，或驱动名拼写不一致；用 7.3 的命令确认 |
| TLS / SSL / certificate 相关错误 | 本地自签名证书场景保持 `DB_ENCRYPT=yes` 且 `DB_TRUST_SERVER_CERTIFICATE=yes`；生产环境应安装受信任证书并设为 `false` |
| `Login failed for user` | 检查 SQL Server 是否开启「SQL Server 和 Windows 身份验证模式」、账号密码是否正确、该登录名是否有目标库权限 |
| 无法连接 `localhost` | 在「SQL Server 配置管理器」中启用 TCP/IP 协议与 1433 端口，并重启 SQL Server 服务；命名实例可把 `DB_SERVER` 写成 `localhost\SQLEXPRESS` |
| `CREATE DATABASE permission denied` | 当前账号无建库权限：请 DBA 先创建空库，再执行 `python -m src.init_db --skip-create-database` |
| 使用 Windows 集成认证 | `.env` 中设 `DB_TRUSTED_CONNECTION=true`，`DB_USER` / `DB_PASSWORD` 可留空 |

### 7.5 手工执行 SQL 脚本（可选）

如果不使用 `python -m src.init_db`，可按以下顺序用 `sqlcmd` 手工执行（`-C` 表示信任服务器证书，`-E` 表示 Windows 集成认证，使用 SQL 登录时改为 `-U 用户名 -P 密码`）：

```powershell
# 1) 在 master 中创建数据库（仅当库不存在时需要）
sqlcmd -S localhost -E -C -i sql\00_create_database.sql

# 2) 建表与覆盖索引
sqlcmd -S localhost -d ChurnAnalytics -E -C -i sql\01_schema_and_indexes.sql

# 3) 创建特征视图
sqlcmd -S localhost -d ChurnAnalytics -E -C -i sql\02_feature_views.sql
```

> 三个脚本均幂等，可重复执行；`sql/00_create_database.sql` 默认库名为 `ChurnAnalytics`，如需修改库名，请同步修改该脚本与 `.env` 中的 `DB_NAME`。

---

## 8. `.env` 配置说明

复制 `.env.example` 为 `.env` 后按实际环境修改（`.env` 已被 `.gitignore` 忽略，不会提交密钥）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DB_SERVER` | `localhost` | SQL Server 地址，命名实例可写 `localhost\SQLEXPRESS` |
| `DB_NAME` | `ChurnAnalytics` | 目标数据库名 |
| `DB_USER` | `sa` | SQL 登录名；集成认证时可留空 |
| `DB_PASSWORD` | 示例占位 | SQL 登录密码（请使用强密码） |
| `DB_DRIVER` | `ODBC Driver 18 for SQL Server` | ODBC 驱动名 |
| `DB_TRUSTED_CONNECTION` | `false` | 设为 `true` 使用 Windows 集成认证 |
| `DB_ENCRYPT` | `yes` | 连接加密 |
| `DB_TRUST_SERVER_CERTIFICATE` | `yes` | 本地开发信任自签名证书；生产建议 `false` 并配置受信任证书 |
| `DB_TIMEOUT` / `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` | `15` / `5` / `10` | 连接超时与连接池参数 |
| `LLM_API_KEY` | 空 | 留空 → Mock 演示模式；填写后启用真实 LLM |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址（DeepSeek 可填 `https://api.deepseek.com/v1`） |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名（DeepSeek 可填 `deepseek-chat`） |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_TOKENS` / `LLM_TEMPERATURE` | `45` / `900` / `0.0` | LLM 调用参数 |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI 监听地址与端口（`python -m api.main` 使用） |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Streamlit 看板调用后端的地址 |
| `API_KEY` | 空 | 留空不鉴权；设置后 `/overview`、`/predict`、`/chat_sql` 需携带 `X-API-Key` 请求头 |
| `API_CORS_ORIGINS` | `*` | 允许的跨域来源，多个用逗号分隔 |
| `ARTIFACTS_DIR` | `artifacts` | 训练产物目录（相对项目根目录或绝对路径） |

**切换 DeepSeek 示例**

```dotenv
LLM_API_KEY=sk-你的真实密钥
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

---

## 9. 数据生成、特征工程与建模细节

### 9.1 模拟数据生成（`src/generate_data.py`）

- 默认 **5000 个用户**、人均约 10 条行为，合计约 **5 万条事件**；默认目标流失率约 **22%**，随机种子 `42` 保证可复现。
- 用户属性：年龄（18~80）、性别、城市、获客渠道、会员等级、注册日期；行为事件包含事件类型、商品品类、设备类型、会话 ID、购买件数、订单金额。
- 流失标签由潜在流失倾向与行为活跃度共同决定，并叠加随机噪声；流失用户倾向于更早停止活跃、购买频次与金额更低。
- 导入方式：`pandas.DataFrame` + `pyodbc` 的 `fast_executemany` 批量写入 `dbo.user_events`，按批提交，避免逐行插入。
- 常用参数：

```powershell
python -m src.generate_data --dry-run                 # 仅内存生成并打印摘要，不连数据库
python -m src.generate_data --truncate                # 清空两张表后重新导入
python -m src.generate_data --users 8000 --seed 7     # 自定义用户数与随机种子
python -m src.generate_data --churn-rate 0.2 --snapshot-date 2026-01-01
```

### 9.2 建模流程（`src/train_model.py`）

1. **读取数据**：从 `dbo.vw_user_rfm_features` 读取用户级特征与 `churn_label`。
2. **EDA**：输出样本量、流失率、数值特征描述统计、类别分布与分组流失率，写入 `artifacts/eda_summary.json`。
3. **统计假设检验**（输出统计量与 p-value）：
   - **Welch t 检验**（不假设方差齐性）：比较流失组与非流失组在 `recency_days`、`monetary`、`frequency` 等数值特征上的均值差异；
   - **卡方检验**：检验 `membership_tier` 与 `churn_label` 是否独立。
4. **预处理管线**：数值特征中位数填充 + 标准化；类别特征众数填充 + 独热编码（`handle_unknown="ignore"`）；所有步骤封装在 `Pipeline` 中，仅在训练折上拟合。
5. **5 折分层交叉验证**：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，三种模型共享完全相同的折划分。
6. **模型对比**：`Logistic Regression`、`Random Forest`、`LightGBM`，统一以 0.5 为决策阈值，计算 ROC-AUC、PR-AUC、F1、Precision、Recall 的均值 ± 标准差，并在终端打印对比表。
7. **最优模型选择**：按 ROC-AUC 均值（并列时参考 PR-AUC）选择最优模型，在完整训练集上重新拟合后保存。
8. **SHAP 可解释性**：对最优模型生成全局特征重要性条形图、beeswarm 图与单样本归因示例；在线预测复用同一解释器返回 Top3 因子。

### 9.3 训练产物（`artifacts/`）

| 文件 | 说明 |
| --- | --- |
| `model.joblib` | 最优模型（含预处理管线与元数据） |
| `metrics.json` | 数据集概况、超参数、假设检验结果、三模型 5 折 CV 明细、最优模型与 SHAP 摘要 |
| `eda_summary.json` | EDA 统计结果 |
| `feature_importance.json` | 全局特征重要性排序 |
| `shap_summary.png` | SHAP 全局特征重要性条形图 |
| `shap_beeswarm.png` | SHAP beeswarm 图 |
| `shap_single_example.json` | 单样本 SHAP 归因示例 |

> `artifacts/*.joblib` 已在 `.gitignore` 中忽略；`metrics.json` 与图片可按需提交，用于在 GitHub 展示真实结果。

---

## 10. FastAPI 接口文档

默认地址：`http://127.0.0.1:8000`。启用鉴权（`.env` 中设置 `API_KEY`）后，除 `/` 与 `/health` 外的接口需要请求头 `X-API-Key: <你的密钥>`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 服务基本信息 |
| `GET` | `/health` | 健康检查：数据库、模型加载状态、LLM 模式、鉴权开关 |
| `GET` | `/overview` | 业务概览与 EDA 聚合数据（看板 Tab 1 数据源） |
| `POST` | `/predict` | 单用户流失预测，返回概率、风险等级与 SHAP Top3 归因 |
| `POST` | `/chat_sql` | 自然语言问数：生成并安全执行 T-SQL，返回表格与摘要 |

**统一错误结构**

```json
{
  "ok": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "面向用户的错误说明",
    "details": "可选细节"
  }
}
```

### 10.1 健康检查

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Depth 6
```

```json
{
  "status": "ok",
  "project": "智能数据分析与用户流失预测系统（MSSQL 版）",
  "version": "1.0.0",
  "database": { "ok": true },
  "model": { "loaded": true, "model_name": "logistic_regression" },
  "llm": { "enabled": false, "mode": "mock" },
  "auth_enabled": false
}
```

> 以上为结构示意，实际字段以运行输出为准。数据库不可用或模型未加载时 `status` 为 `degraded`，此时 `/predict` 返回 `503`。

### 10.2 业务概览

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/overview" | ConvertTo-Json -Depth 6
```

### 10.3 单用户流失预测

```powershell
$body = @{
    user_id  = 10001
    features = @{
        recency_days     = 45
        membership_tier  = "金卡会员"
    }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" `
    -ContentType "application/json; charset=utf-8" `
    -Body $body | ConvertTo-Json -Depth 8
```

如果启用了 `API_KEY`，追加请求头：`-Headers @{ "X-API-Key" = "你的密钥" }`。

`features` 为可选字段，用于覆盖个别特征做 What-if 分析；键必须属于模型特征列，禁止提交 `churn_label`、`churn_date`、`user_id` 等非特征列，否则返回 `422`。

**响应示例（结构示意）**

```json
{
  "ok": true,
  "user_id": 10001,
  "churn_probability": 0.37,
  "predicted_label": 0,
  "prediction_label": "留存",
  "threshold": 0.5,
  "risk_level": "medium",
  "risk_label": "中风险",
  "top_factors": [
    {
      "feature": "recency_days",
      "label": "最近活跃间隔（天）",
      "contribution": 0.21,
      "direction": "increases_risk",
      "direction_label": "提升流失风险",
      "value": 45.0
    }
  ],
  "base_value": 0.12,
  "overrides_applied": ["recency_days", "membership_tier"],
  "profile": { "user_id": 10001 },
  "model": { "model_name": "lightgbm" },
  "latency_ms": 42.5
}
```

> 示例中的概率与 SHAP 数值仅用于说明结构，真实结果以运行输出为准。

### 10.4 智能问数

```powershell
$body = @{ question = "各获客渠道的流失率对比" } | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/chat_sql" `
    -ContentType "application/json; charset=utf-8" `
    -Body $body | ConvertTo-Json -Depth 8
```

**Python `requests` 示例**

```python
import requests

BASE_URL = "http://127.0.0.1:8000"
headers = {"X-API-Key": "你的密钥"}  # 未启用 API_KEY 时可省略

resp = requests.post(
    f"{BASE_URL}/chat_sql",
    json={"question": "近 30 天 GMV 趋势"},
    headers=headers,
    timeout=60,
)
resp.raise_for_status()
data = resp.json()
print(data["sql"])
print(data["summary"])
print(data["columns"], data["row_count"])
```

**响应示例（结构示意）**

```json
{
  "ok": true,
  "question": "各获客渠道的流失率对比",
  "sql": "SELECT TOP (200) ...",
  "columns": ["acquisition_channel", "users", "churn_rate"],
  "rows": [{ "acquisition_channel": "自然流量", "users": 1200, "churn_rate": 0.21 }],
  "row_count": 6,
  "truncated": false,
  "summary": "各渠道流失率对比：……",
  "summary_mode": "rule",
  "mode": "mock",
  "intent": "channel_churn_rate",
  "intent_label": "各获客渠道流失率"
}
```

**`curl` 示例（Git Bash / Linux / macOS）**

```bash
curl -X POST "http://127.0.0.1:8000/chat_sql" \
  -H "Content-Type: application/json" \
  -d '{"question": "各会员等级的流失率"}'
```

---

## 11. Streamlit 看板

启动：`streamlit run app\dashboard.py`，默认访问 <http://localhost:8501>。看板所有业务数据均通过 FastAPI 获取，不直接连接数据库、也不直接加载模型文件。

| 页签 | 内容 |
| --- | --- |
| **① 业务概览与 EDA** | KPI 指标卡（总用户、流失率、流失用户数、平均年龄、累计 GMV、人均消费、平均购买次数、平均活跃间隔）；Plotly 图表：渠道流失率、会员等级流失率、城市 TOP15 流失率、RFM 客群流失率、事件类型分布、近 30 天 GMV 与订单趋势、活跃间隔分桶、购买频次分桶；支持 60 秒缓存与手动刷新 |
| **② 单用户实时流失预测** | 输入 `user_id`，可选覆盖数值 / 类别特征做 What-if；展示流失概率仪表盘、风险等级、决策阈值、模型与耗时；以水平条形图展示 SHAP Top3 因子并附明细表；在浏览器会话中保留上次预测结果 |
| **③ 智能问数助手** | 对话式提问，提供示例问题按钮与清空对话；展示自然语言摘要、结果数据表、生成的 T-SQL、实际执行模式（Mock / LLM）、摘要模式、行数与耗时；错误分类提示（参数错误、鉴权、上游 LLM 异常、服务不可用等） |

**侧边栏状态**：展示后端连接状态、数据库 / 模型 / LLM 模式（Mock 或 LLM）、鉴权是否启用，并提供 Swagger 文档链接。

### 11.1 看板截图（本地实跑）

> 以下三张截图来自本地 SQL Server 实跑环境（5,000 名合成用户），直接展示在 GitHub README 中。

![业务概览与 EDA](docs/images/01_overview.png)

![单用户实时预测与 SHAP 归因](docs/images/02_predict_shap.png)

![智能问数助手 Text-to-SQL](docs/images/03_text_to_sql.png)

| 截图 | 文件 | 对应内容 |
| --- | --- | --- |
| 图 1 | `docs/images/01_overview.png` | Tab 1 KPI 卡片 + 渠道 / 会员等级流失率图 |
| 图 2 | `docs/images/02_predict_shap.png` | Tab 2 流失概率仪表盘 + SHAP Top3 条形图 |
| 图 3 | `docs/images/03_text_to_sql.png` | Tab 3 自然语言提问、生成的 T-SQL 与结果表 |

**截图导出步骤**

1. 在两个终端分别启动后端 `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` 与看板 `python -m streamlit run app\dashboard.py --server.port 8501`，浏览器打开 <http://localhost:8501>。
2. `01_overview.png`：停留在 Tab ①「📊 业务概览与 EDA」，截取顶部 KPI 卡片（总用户 5,000 / 流失率 22.8% / 流失用户 1,140）及渠道、会员等级流失率图表（未改数据时默认即可）。
3. `02_predict_shap.png`：切到 Tab ②「🎯 单用户流失预测」，保持默认 `user_id = 10001` 点击「开始预测」，截取流失概率仪表盘、风险等级与 SHAP Top3 贡献条形图。
4. `03_text_to_sql.png`：切到 Tab ③「💬 智能问数助手」，点击示例问题「各获客渠道的流失率对比」等待返回，截取自然语言分析总结 + 生成的 T-SQL + 结果数据表。
5. 将三张 PNG 保存为上面的文件名放入 `docs/images/`（当前仓库已包含这 3 张截图）。

---

## 12. 模型评估（真实运行结果）

> 以下结果来自本机 SQL Server `ChurnAnalytics` 中 `dbo.vw_user_rfm_features` 的 **5,000 名用户**（流失 1,140 人，流失率 22.80%），由 `python -m src.train_model` 实际训练生成；原始记录见 `artifacts/metrics.json`。

### 12.1 三模型 5 折分层交叉验证对比

| 模型 | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | **0.7288 ± 0.0192** | 0.4461 ± 0.0200 | 0.2929 ± 0.0219 | 0.5620 ± 0.0264 | 0.1982 ± 0.0179 | 线性基线，可解释性强（本次最优） |
| Random Forest | 0.7202 ± 0.0146 | **0.4466 ± 0.0123** | **0.3135 ± 0.0367** | **0.6047 ± 0.0354** | 0.2123 ± 0.0302 | Bagging 集成 |
| LightGBM | 0.6982 ± 0.0151 | 0.4067 ± 0.0168 | 0.3095 ± 0.0262 | 0.4941 ± 0.0460 | **0.2254 ± 0.0190** | GBDT 集成 |
| **最优模型：Logistic Regression** | **0.7288 ± 0.0192** | 0.4461 ± 0.0200 | 0.2929 ± 0.0219 | 0.5620 ± 0.0264 | 0.1982 ± 0.0179 | 按 ROC-AUC 均值自动选出并保存到 `artifacts/model.joblib` |

表中为 5 折 `StratifiedKFold`（`shuffle=True, random_state=42`）的均值 ± 标准差，统一决策阈值为 `0.5`。数据为模拟生成，指标仅用于演示流程，不代表真实线上效果；当前召回率偏低，后续可通过阈值调优与代价敏感学习改进。

**为什么最优模型胜出**：按主选指标 ROC-AUC，Logistic Regression（0.7288）领先 Random Forest（0.7202）约 0.9 个百分点、领先 LightGBM（0.6982）约 3.1 个百分点，且折间标准差更小（±0.0192）、单次 5 折训练仅约 0.28s、配合线性 SHAP 可直接给出方向性归因；这与 12.2 中 `recency_days` / `frequency` / `monetary` 的组间显著差异一致——合成数据上的流失信号与 RFM / 活跃度特征近似单调，线性模型的方差更低、泛化更稳，因此在约 5,000 样本规模下胜过树模型。值得注意的是，若更看重 F1 / Precision，Random Forest 更优（F1 0.3135、Precision 0.6047）；若更看重 Recall，LightGBM 最高（0.2254），因此实际落地应结合误判成本与阈值调优再做最终选型。

### 12.2 统计假设检验

| 检验 | 变量 | 统计量 | p-value | 显著性结论（α = 0.05） |
| --- | --- | --- | --- | --- |
| Welch t 检验（流失 vs 非流失） | `recency_days` | 16.5351 | 2.756e-56 | 显著（流失组均值更高：104.08 vs 44.13 天） |
| Welch t 检验（流失 vs 非流失） | `monetary` | -12.9641 | 2.047e-37 | 显著（流失组均值更低：117.11 vs 271.98 元） |
| Welch t 检验（流失 vs 非流失） | `frequency` | -15.4176 | 1.611e-51 | 显著（流失组均值更低：0.37 vs 0.80 次） |
| 卡方检验（独立性） | `membership_tier` × `churn_label` | 115.7660 | 6.297e-25 | 显著（Cramér's V = 0.1522，会员等级与流失相关） |

> 具体参与检验的数值特征以 `artifacts/metrics.json` 的 `hypothesis_tests` 字段为准；p < 0.05 表示在 0.05 显著性水平下拒绝原假设。

---

## 13. Text-to-SQL 与 LLM / Mock 模式

### 13.1 执行流程

```text
自然语言问题
   │
   ├─ 未配置 LLM_API_KEY ──► Mock 规则意图识别 ──► 参数化模板生成 T-SQL
   │
   └─ 已配置 LLM_API_KEY ──► System Prompt（T-SQL Schema + 业务规则 + 只读约束）
                              ──► OpenAI 兼容接口生成单条 T-SQL
   │
   ▼
方言检查（仅允许 T-SQL：TOP / DATEADD / DATEDIFF / DATETIME2 等）
   ▼
只读安全校验（仅 SELECT / WITH；拦截写操作、DDL、EXEC 等；注入 / 收紧 TOP）
   ▼
SQL Server 执行（行数截断）
   ▼
自然语言分析总结（LLM 摘要，失败时降级为规则摘要）
   ▼
返回 { sql, columns, rows, row_count, summary, mode, ... }
```

### 13.2 Mock 演示模式（默认）

未配置 `LLM_API_KEY` 时，系统自动进入 Mock 模式，**无需任何外部网络或密钥**即可演示完整问数链路。内置意图包括：

| 意图 | 示例问题 |
| --- | --- |
| 整体流失概览 | 「整体流失率是多少？」 |
| 各渠道流失率 | 「各获客渠道的流失率对比」 |
| 会员等级流失率 | 「各会员等级的流失率」 |
| 城市流失率 | 「不同城市的流失情况」 |
| RFM 客群分析 | 「RFM 客群分布与流失率」 |
| 高流失风险用户名单 | 「列出高流失风险用户 TOP 20」 |
| 近 30 天 GMV 趋势 | 「近 30 天 GMV 趋势」 |
| 事件类型分布 | 「用户行为事件类型分布」 |

Mock 模式仍会生成真实可执行的 T-SQL 并经过同一套安全校验与数据库执行流程，只是 SQL 由规则模板产生、摘要由规则生成。

### 13.3 LLM 模式

配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 后自动启用。Prompt 中注入：

- `dbo.users`、`dbo.user_events`、`dbo.vw_user_rfm_features` 的字段、类型与中文含义；
- 业务口径（流失率 = `churn_label = 1` 占比、金额单位、时间窗口相对 `snapshot_ts` 等）；
- 方言硬约束（仅 T-SQL，禁止其他数据库方言关键字）；
- 只读约束（仅允许单条 `SELECT` / `WITH`，最多返回有限行）。

LLM 生成的 SQL 不会直接执行：必须依次通过 `lint_tsql_dialect` 方言检查、`validate_readonly_sql` 只读校验，再由 `run_readonly_sql` 执行。LLM 调用失败或摘要失败时具备超时与规则降级路径，不影响 `/health` 与预测接口。

---

## 14. 安全设计

### 14.1 只读 SQL 网关（`src/db.py`）

- **语句类型白名单**：仅允许以 `SELECT` 或 `WITH` 开头的单条语句；拒绝多语句拼接（分号后追加语句）与注释混淆绕过。
- **关键字黑名单（正则 + 词法）**：拦截 `INSERT`、`UPDATE`、`DELETE`、`DROP`、`ALTER`、`TRUNCATE`、`EXEC`（含 `EXECUTE`）、`CREATE`、`MERGE`、`GRANT`、`REVOKE` 等写操作与 DDL / 权限语句。
- **系统对象与存储过程防护**：拦截 `xp_` / `sp_` 系统存储过程调用与系统视图访问尝试。
- **强制行数上限**：自动为查询注入 `TOP (200)`，或在已有 `TOP` 时收紧到允许上限；硬上限为 1000；执行层再配合 `fetchmany` 截断结果，返回 `truncated` 标记。
- **参数化与只读执行**：业务查询通过 SQLAlchemy + `pyodbc` 执行；应用侧使用低权限只读账号是推荐的生产部署方式。

### 14.2 其他安全实践

- 真实密钥只放在 `.env`（已被 `.gitignore` 忽略），日志与 `/health` 仅输出脱敏配置摘要；
- `/predict` 的 `features` 覆盖白名单校验，禁止提交标签、时间戳等非特征列；
- `API_KEY` 启用后，鉴权比较使用 `secrets.compare_digest` 常量时间比较，避免时序侧信道；
- 数据库错误返回统一错误结构，不向前端泄露连接串或堆栈细节；
- Streamlit 不直连数据库，只能通过受控 API 访问数据。

---

## 15. 测试与质量保障

```powershell
# 运行全部纯逻辑单元测试（不需要数据库、不需要安装 ML 依赖）
python -m unittest discover -s tests -v

# 如果安装了 requirements-dev.txt，也可使用 pytest
pytest -q

# 全量语法编译检查
python -m compileall -q src api app tests
```

测试覆盖范围：

- `tests/test_db_safety.py`：只读 SQL 校验——关键字拦截、仅 SELECT/WITH、多语句、注释混淆、TOP 注入 / 收紧、行数上限等；
- `tests/test_schema_and_mock_sql.py`：T-SQL 方言静态扫描、Schema 契约、视图列与特征列一致性、Mock 模板 SQL 的 T-SQL 合规性；
- `tests/test_text_to_sql.py`：Mock 意图识别、LLM 响应解析与降级、摘要生成、执行编排等纯逻辑路径。

> 这些测试只验证不依赖 SQL Server 与第三方 ML 库的纯逻辑，**不能替代真实的端到端运行验证**。

---

## 16. 常见问题（FAQ）

**Q1：启动时报「模型尚未加载」或 `/predict` 返回 503？**
A：先执行 `python -m src.train_model` 生成 `artifacts/model.joblib`，再重启 FastAPI。`/health` 的 `model.message` 与 `model.retrain_command` 会给出原因与重训命令。

**Q2：训练时提示数据库连接失败？**
A：先用 `python -m src.init_db` 验证连接。重点检查 ODBC Driver 18 是否安装、SQL Server TCP/IP 1433 是否启用、账号密码与认证模式是否正确、本地自签名证书场景 `DB_TRUST_SERVER_CERTIFICATE=yes`。

**Q3：没有 LLM API Key 可以演示吗？**
A：可以。未配置 `LLM_API_KEY` 时自动使用 Mock 模式，8 类常见业务问题均可生成真实可执行的 T-SQL 并查询 SQL Server。

**Q4：切换 DeepSeek 后报模型或地址错误？**
A：确认 `LLM_BASE_URL` 为 OpenAI 兼容地址（DeepSeek 使用 `https://api.deepseek.com/v1`），`LLM_MODEL=deepseek-chat`，并确认网络可访问与 Key 有效。上游异常会返回 502 类错误并携带可读说明，不影响其他接口。

**Q5：Streamlit 打不开或提示连接不到后端？**
A：确认 FastAPI 已在另一终端运行于 `API_BASE_URL` 指定地址；若修改了后端端口，请同步修改 `.env` 中 `API_BASE_URL` 或侧边栏设置并刷新缓存。

**Q6：SQL 脚本为什么使用 `TOP` 而不是其他数据库的分页写法？**
A：本项目统一使用 Microsoft SQL Server 的 T-SQL 方言：`TOP`、`DATEADD`、`DATEDIFF`、`DATETIME2(0)`、`NTILE` 等；`src/text_to_sql.py` 的方言检查也会拒绝非 T-SQL 写法。

**Q7：生成的数据每次都不一样？**
A：默认随机种子固定为 `42`；可通过 `--seed` 指定其他种子。`--snapshot-date` 可固定观测快照日期，便于结果复现。

**Q8：Python 3.13 / 3.14 下安装 SHAP 或 LightGBM 失败？**
A：这些库对最新 Python 版本的预编译 wheel 支持可能滞后。建议使用 **Python 3.11** 创建虚拟环境（见 7.2 的 `py -3.11 -m venv .venv`）。

---

## 17. 当前验证状态（如实说明）

本项目已在本地 SQL Server 2022 上完成端到端实跑，结果如下：

| 环节 | 状态 | 实际结果 |
| --- | --- | --- |
| 源码静态检查 | ✅ 已完成 | `python -m compileall -q src api app tests` 通过 |
| 纯逻辑单元测试 | ✅ 已完成 | **73 个**单元测试全部通过 |
| SQL 脚本真实执行 | ✅ 已完成 | `dbo.users`、`dbo.user_events`、`dbo.vw_user_rfm_features` 已创建 |
| 模拟数据导入 | ✅ 已完成 | **5,000 名用户 / 42,368 条行为事件 / 5,000 行特征视图**，实际流失率 22.80% |
| 模型训练与 SHAP 产物 | ✅ 已完成 | 5 折 CV 完成，最优模型 Logistic Regression（ROC-AUC 0.7288）；`artifacts/` 已生成模型、指标与 SHAP 图 |
| FastAPI / Streamlit 实跑 | ✅ 已完成 | `/health`、`/overview`、`/predict`、`/chat_sql` 与看板健康检查均通过 |
| 文档与开源收尾 | ✅ 已完成 | 真实指标、Data Note、`.gitignore` 与 73 个单元测试均已就绪；`docs/images/` 下 3 张看板截图已补齐并在 README 11.1 展示 |

**当前开发环境实测配置**（供复现参考）：

- 使用 conda 环境 `churn-mssql`，Python **3.11.15**，已安装 `requirements.txt` 全部依赖；
- 本机数据库为 **Microsoft SQL Server 2022**，数据库名 `ChurnAnalytics`，TCP 1433 可连接；
- 本机仅安装 **ODBC Driver 17 for SQL Server**，因此本地 `.env` 使用 `DB_DRIVER=ODBC Driver 17 for SQL Server`；`.env.example` 仍默认 ODBC Driver 18，按实际环境二选一即可；
- 当前 `.env` 已配置可用的 OpenAI 兼容网关模型，`/chat_sql` 走真实 LLM 模式；清空 `LLM_API_KEY` 后会自动切换 Mock 演示模式；
- 模型指标与验证状态已按真实运行结果回填；如重新造数或调整特征，请重新运行 `python -m src.train_model` 后再启动服务。

---

## 18. 后续 Roadmap

- [ ] 接入真实业务数据，补充时间外验证（Out-of-Time Validation）与概率校准曲线
- [ ] 增加阈值调优与业务成本敏感评估（误判成本 vs 召回收益）
- [ ] 为 `/chat_sql` 增加查询结果缓存、审计日志与更细粒度的只读数据库账号
- [ ] 使用 Docker Compose 一键拉起 SQL Server + API + 看板（注意 Linux 容器中 SQL Server 的内存要求）
- [ ] 增加 GitHub Actions：静态检查、单元测试、依赖安全扫描
- [ ] 将 Streamlit 看板部署到内网或云服务器，并补充真实截图到 README

---

## 19. 开源说明

仓库中已通过 `.gitignore` 排除 `.env`、虚拟环境与 `*.joblib` 模型文件，请勿提交真实数据库密码、LLM API Key 或包含敏感信息的截图。如需正式开源，可在仓库根目录自行添加 `LICENSE` 文件（例如 MIT 或 Apache-2.0）。

如果这个项目对你有帮助，欢迎 Star、Fork 并提交 Issue / PR。
