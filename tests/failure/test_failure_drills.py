"""Phase 26 — failure drills (EHR down, graceful Host errors)."""

from __future__ import annotations

from pathlib import Path

import pytest

from discharge_ai.infra.config import clear_settings_cache
from discharge_ai.infra.faiss_store import FaissStore
from services.orchestrator.pipeline import PipelineDeps, process_patient


@pytest.fixture
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()


@pytest.fixture
def reports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    clear_settings_cache()
    return tmp_path / "reports"


@pytest.mark.phase26
def test_ehr_down_graceful_error(
    mock_llm,
    reports_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import services.mcp_clinical.tools.ehr_validator as mod
    from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

    def boom(patient_id: str, **kwargs):
        raise EhrUnavailableError("EHR_UNAVAILABLE", "connection refused (failure drill)")

    monkeypatch.setattr(mod, "fetch_ehr_chart", boom)
    deps = PipelineDeps(faiss_store=FaissStore(root=tmp_path / "vb", dim=384), push_events=[])
    out = process_patient(
        "P1019",
        deps=deps,
        use_fixture_case=True,
        trace_id="fail-ehr-down",
    )
    assert out.get("error") is not None, out
    err = out["error"]
    code = err.get("code") if isinstance(err, dict) else None
    message = err.get("message") if isinstance(err, dict) else str(err)
    assert code == "EHR_UNAVAILABLE" or "EHR" in str(code or message).upper()
    assert out["summary"] is None
    assert out.get("indexed") is not True


@pytest.mark.phase26
def test_unknown_patient_fixture_fails_fast(mock_llm, tmp_path: Path, reports_dir: Path):
    deps = PipelineDeps(faiss_store=FaissStore(root=tmp_path / "vb", dim=384), push_events=[])
    with pytest.raises(FileNotFoundError):
        process_patient(
            "P9999",
            deps=deps,
            use_fixture_case=True,
            trace_id="fail-unknown",
        )
