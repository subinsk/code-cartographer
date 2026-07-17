import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TEST_DATA = ROOT / ".data" / "pytest"
os.environ["CC_DATA_DIR"] = str(_TEST_DATA)
os.environ["CC_CHROMA_DIR"] = str(_TEST_DATA / "chroma")
os.environ["CC_LLM_CACHE_DIR"] = str(_TEST_DATA / "llm-cache")
os.environ["CC_REPOS_DIR"] = str(_TEST_DATA / "repos")


@pytest.fixture(scope="session", autouse=True)
def _clean_test_data():
    """Start every test session from an empty index so incremental-reindex and
    freshly-built-index assertions are deterministic."""
    if _TEST_DATA.exists():
        shutil.rmtree(_TEST_DATA, ignore_errors=True)
    _TEST_DATA.mkdir(parents=True, exist_ok=True)
    yield
