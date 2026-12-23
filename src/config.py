"""项目配置：从项目根目录的 .env 与环境变量读取全部运行参数。

设计原则：
- 所有配置集中在此处，其他模块只依赖 ``settings`` / ``get_settings()``；
- 不在代码中硬编码任何密钥或连接串；
- ``.env`` 缺失时也能使用安全的默认值（仅 DB 连接会在真正访问数据库时报错提示）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：.../churn-analytics-mssql
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# 已存在的环境变量优先（便于容器 / CI 注入），.env 只做补充
if ENV_FILE.exists():
    load_dotenv(ENV_FILE, override=False)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _quote_odbc(value: str) -> str:
    """ODBC 连接串取值用花括号包裹，内部右花括号需转义为双花括号。"""
    return "{" + str(value).replace("}", "}}") + "}"


@dataclass(frozen=True)
class Settings:
    """不可变配置对象（字段均来自环境变量，见 .env.example）。"""

    # ---------- SQL Server ----------
    db_server: str = "localhost"
    db_name: str = "ChurnAnalytics"
    db_user: str = "sa"
    db_password: str = ""
    db_driver: str = "ODBC Driver 18 for SQL Server"
    db_trusted_connection: bool = False
    db_encrypt: bool = True
    db_trust_server_certificate: bool = True
    db_timeout: int = 15
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # ---------- LLM（OpenAI 兼容接口）----------
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 45
    llm_max_tokens: int = 900
    llm_temperature: float = 0.0

    # ---------- FastAPI ----------
    api_key: str = ""
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    api_cors_origins: str = "*"

    # ---------- 训练产物 ----------
    artifacts_dir: str = "artifacts"

    # ------------------------------------------------------------------ 路径
    @property
    def artifacts_path(self) -> Path:
        path = Path(self.artifacts_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def model_path(self) -> Path:
        return self.artifacts_path / "model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_path / "metrics.json"

    @property
    def eda_summary_path(self) -> Path:
        return self.artifacts_path / "eda_summary.json"

    @property
    def feature_importance_path(self) -> Path:
        return self.artifacts_path / "feature_importance.json"

    @property
    def shap_summary_path(self) -> Path:
        return self.artifacts_path / "shap_summary.png"

    @property
    def shap_example_path(self) -> Path:
        return self.artifacts_path / "shap_single_example.json"

    # ------------------------------------------------------------------ 标志位
    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key.strip())

    @property
    def cors_origins(self) -> list[str]:
        raw = self.api_cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    # ------------------------------------------------------------------ 连接串
    def build_odbc_connect_string(self) -> str:
        """构造 pyodbc 连接串（Driver 18 + Encrypt + TrustServerCertificate）。"""
        parts = [
            f"DRIVER={_quote_odbc(self.db_driver)}",
            f"SERVER={_quote_odbc(self.db_server)}",
            f"DATABASE={_quote_odbc(self.db_name)}",
        ]
        if self.db_trusted_connection:
            parts.append("Trusted_Connection=yes")
        else:
            parts.append(f"UID={_quote_odbc(self.db_user)}")
            parts.append(f"PWD={_quote_odbc(self.db_password)}")
        parts.append(f"Encrypt={'yes' if self.db_encrypt else 'no'}")
        parts.append(f"TrustServerCertificate={'yes' if self.db_trust_server_certificate else 'no'}")
        return ";".join(parts) + ";"

    def safe_summary(self) -> dict[str, object]:
        """用于日志 / /health 的非敏感配置摘要（绝不包含密码与密钥）。"""
        return {
            "db_server": self.db_server,
            "db_name": self.db_name,
            "db_driver": self.db_driver,
            "db_trusted_connection": self.db_trusted_connection,
            "db_encrypt": self.db_encrypt,
            "llm_enabled": self.llm_enabled,
            "llm_base_url": self.llm_base_url if self.llm_enabled else "",
            "llm_model": self.llm_model if self.llm_enabled else "",
            "auth_enabled": self.auth_enabled,
            "artifacts_path": str(self.artifacts_path),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """读取环境变量并缓存 Settings 单例。"""
    return Settings(
        db_server=_env("DB_SERVER", "localhost"),
        db_name=_env("DB_NAME", "ChurnAnalytics"),
        db_user=_env("DB_USER", "sa"),
        db_password=os.getenv("DB_PASSWORD", ""),
        db_driver=_env("DB_DRIVER", "ODBC Driver 18 for SQL Server"),
        db_trusted_connection=_env_bool("DB_TRUSTED_CONNECTION", False),
        db_encrypt=_env_bool("DB_ENCRYPT", True),
        db_trust_server_certificate=_env_bool("DB_TRUST_SERVER_CERTIFICATE", True),
        db_timeout=_env_int("DB_TIMEOUT", 15),
        db_pool_size=_env_int("DB_POOL_SIZE", 5),
        db_max_overflow=_env_int("DB_MAX_OVERFLOW", 10),
        llm_api_key=_env("LLM_API_KEY", ""),
        llm_base_url=_env("LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_model=_env("LLM_MODEL", "gpt-4o-mini"),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 45),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 900),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
        api_key=_env("API_KEY", ""),
        api_host=_env("API_HOST", "127.0.0.1"),
        api_port=_env_int("API_PORT", 8000),
        api_base_url=_env("API_BASE_URL", "http://127.0.0.1:8000"),
        api_cors_origins=_env("API_CORS_ORIGINS", "*"),
        artifacts_dir=_env("ARTIFACTS_DIR", "artifacts"),
    )


def reload_settings() -> Settings:
    """清除缓存并重新读取配置（测试 / 热更新场景使用）。"""
    get_settings.cache_clear()
    return get_settings()


# 模块级快捷引用
settings: Settings = get_settings()