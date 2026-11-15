"""Pinned source and fixed paths. Change these only together with PROTOCOL.md."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# One manifestation of Regulation (EU) 2024/1689 (CELEX 32024R1689), English XHTML,
# as served by the Publications Office Cellar. The CELEX URI
# http://publications.europa.eu/resource/celex/32024R1689 redirects here today,
# but may point to a newer manifestation later, so the pin is on this URL and its hash.
SOURCE_URL = (
    "https://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1"
)
SOURCE_SHA256 = "8f0b656302f9864cc87e040c371f209a9d65ae1a6cecc25ca5eb737e872d721a"
RAW_PATH = DATA_DIR / "raw" / "aiact_en.xhtml"

UNITS_PATH = DATA_DIR / "processed" / "units.jsonl"
QUESTIONS_DIR = DATA_DIR / "questions"

# Question-set targets from PROTOCOL.md. `questions validate --final` enforces them.
TARGET_COUNTS = {"dev": 50, "test": 100}
TARGET_UNANSWERABLE_SHARE = 0.25
UNANSWERABLE_SHARE_TOLERANCE = 0.05
