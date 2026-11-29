from zoneinfo import ZoneInfo
from typing import Literal

from datetime import datetime

from pathlib import Path


timezone = ZoneInfo("Europe/Berlin")

PROJECT_DIR = Path(__file__).resolve().parent
CASE_DIR = PROJECT_DIR / "data" / "sample_case"
METRICS_PATH = CASE_DIR / "metrics.json"
INVENTORY_PATH = CASE_DIR / "inventory.json"
TEST_CASES_PATH = CASE_DIR / "test_cases.json"
RUNS_PATH = PROJECT_DIR / "runs"


METRIC_FIELDS = {
    "cpu": ["usage_percent"],
    "ram": ["used_percent", "used_bytes", "total_bytes"],
    "disk": ["used_percent", "used_bytes", "total_bytes"],
}
ALL_METRICS = Literal[tuple(METRIC_FIELDS)]

INVENTORY_SECTIONS = {
    "hardware": {"key":"name", "search": ["name", "type", "manufacturer", "model"]},
    "os": {"key": "name", "search": ["name","edition"]},
    "drivers": {"key": "device", "search": ["device", "provider"]},
    "software": {"key": "name", "search": ["name", "publisher"]},
    "startup": {"key": "name", "search": ["name", "command"]},
    "services": {"key": "name", "search": ["name", "display_name"]},
}

ALL_INVENTORY = Literal[tuple(INVENTORY_SECTIONS)]

FIXED_NOW: datetime | None = datetime(2026, 11, 22, 12, 0, tzinfo=timezone)
# FIXED_NOW = None 

def now() -> datetime:
    """Єдине джерело «зараз» для всього проєкту."""
    return FIXED_NOW or datetime.now(timezone)

MAX_SNAPSHOT_AGE_HOURS = 24 * 3
RETURN_STALE_INVENTORY = True

MAX_STEPS = 10
AGENT_TIMEOUT_S = 180

LLM_PROVIDER = "ollama" # "ollama"/"openai"
LLM_MODEL = "gemma4:12b" # "gemma4:12b"/"qwen3.5:latest"/"qwen3.5:4b"/"gpt-6-luna"

LLM_TEMPERATURE = 0 # determenistic answer
LLM_REQUEST_TIMEOUT_S = 30
LLM_COLD_START_TIMEOUT = 120
