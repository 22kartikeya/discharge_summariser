"""Shared pytest fixtures for the Discharge AI test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load local .env so live Bedrock tests see AWS_* without manual export
load_dotenv(PROJECT_ROOT / ".env")

# Allow `import services.*` during tests without packaging services yet
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT
