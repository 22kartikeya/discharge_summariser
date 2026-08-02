# Discharge AI — FA5 Capstone

Agentic AI system for automated hospital discharge summaries.

**Frameworks:** LangGraph · Google ADK · Agno  
**Protocols:** MCP (6 primitives) · A2A (streaming + non-streaming + push)  
**Runtime:** Local Python processes only — **no Docker**

## Status

| Phase | Status |
|-------|--------|
| 01 — Project Skeleton | Done — [phase_01](docs/phase_explanations/phase_01_project_skeleton.md) |
| 02 — Configuration | Done — [phase_02](docs/phase_explanations/phase_02_configuration.md) |
| 03 — Data Seed | Done — [phase_03](docs/phase_explanations/phase_03_data_seed.md) |
| 04 — Domain Models | Done — [phase_04](docs/phase_explanations/phase_04_domain_models.md) |
| 05 — Mock EHR | Done — [phase_05](docs/phase_explanations/phase_05_mock_ehr.md) |
| 06 — A2A Common Kit | Done — [phase_06](docs/phase_explanations/phase_06_a2a_common.md) |
| 07 — Primary MCP Bootstrap | Done — [phase_07](docs/phase_explanations/phase_07_mcp_primary_bootstrap.md) |
| 08 — Roots + Watcher | Done — [phase_08](docs/phase_explanations/phase_08_roots_watcher.md) |
| 09 — Resources + Prompts | Done — [phase_09](docs/phase_explanations/phase_09_resources_prompts.md) |
| 10 — Clinical Data Harvester | Done — [phase_10](docs/phase_explanations/phase_10_clinical_data_harvester.md) |
| 11 — Lang Bridge + Sampling | Done (live Bedrock) — [phase_11](docs/phase_explanations/phase_11_lang_bridge_sampling.md) |
| 12 — Rules Engine + Elicitation | Done — [phase_12](docs/phase_explanations/phase_12_rules_engine_elicitation.md) |
| 13 — EHR Validation | Done — [phase_13](docs/phase_explanations/phase_13_ehr_validation.md) |
| 14 — Insight Reporter | Done — [phase_14](docs/phase_explanations/phase_14_clinical_insight_reporter.md) |
| 15 — Secondary MCP Analytics | Done — [phase_15](docs/phase_explanations/phase_15_secondary_mcp_analytics.md) |
| 16 — Monitor Agent | Done — [phase_16](docs/phase_explanations/phase_16_monitor_agent.md) |
| 17 — Extractor Agent | Done — [phase_17](docs/phase_explanations/phase_17_extractor_agent.md) |
| 18 — Normalizer Agent | Done — [phase_18](docs/phase_explanations/phase_18_normalizer_agent.md) |
| 19 — Validator Agent | Done — [phase_19](docs/phase_explanations/phase_19_validator_agent.md) |
| 20 — Summary Agent | Done — [phase_20](docs/phase_explanations/phase_20_summary_agent.md) |
| 21 — RAG Agent | Done — [phase_21](docs/phase_explanations/phase_21_rag_agent.md) |
| 22 — Host Orchestrator | Done — [phase_22](docs/phase_explanations/phase_22_host_orchestrator.md) |
| 23 — HITL Dashboard | Done — [phase_23](docs/phase_explanations/phase_23_hitl_dashboard.md) |
| 24 — RAI + LangFuse | Done — [phase_24](docs/phase_explanations/phase_24_rai_langfuse.md) |
| 25 — Local Lab Runner | Done — [phase_25](docs/phase_explanations/phase_25_local_lab_runner.md) |
| 26 — E2E Fixture Matrix | Done — [phase_26](docs/phase_explanations/phase_26_e2e_fixture_matrix.md) |

## Quick start (local lab — no Docker)

```bash
# One-shot: venv, deps, .env check, seed data, EHR export, Bedrock smoke
./scripts/setup_local.sh

source .venv/bin/activate

# Bring up the full FA5 mesh (EHR + MCP + agents + Host + HITL)
./scripts/run_lab.sh
./scripts/smoke_ports.sh   # optional re-check

# UIs
#   Host API / push : http://127.0.0.1:8083
#   Gradio          : http://127.0.0.1:8084
#   HITL Streamlit  : http://127.0.0.1:8501

./scripts/stop_lab.sh      # clean shutdown

# Full suite (includes live Bedrock tests when AWS_* are set)
pytest -q

# Offline-only (skip Sampling / Bedrock)
pytest -m "not live" -q

# Single phase
pytest -m phase25 -v
```

**Required in `.env` (already present if you copied `.env.example`):**

| Key | Purpose |
|-----|---------|
| `AGENT_AUTH_TOKEN` | Local shared secret for A2A HTTP (`X-Agent-Auth-Token`) — default `change-me-local-dev` |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | Only when `LLM_MODE=live` (phases 11/17/18 + `@pytest.mark.live`) |
| `BEDROCK_*_MODEL_ID` | Nova Lite + Command R+ + Cohere embed (see `.env.example`) |
| `LANGFUSE_*` | Optional Phase 24 tracing (`LANGFUSE_ENABLED=true` + keys) |

Most unit/MCP/validator tests do **not** need AWS. Live Sampling / Normalizer / Extractor LLM paths do.

Manual single-service starts (tests usually in-process):

```bash
python -m services.mock_ehr          # :8050
python -m services.mcp_clinical      # :8200
python -m services.mcp_analytics     # :8201
python -m services.agent_extractor   # :8100
python -m services.agent_validator   # :8101
python -m services.agent_normalizer  # :8102
python -m services.agent_monitor     # :8103
python -m services.agent_summary     # :8104
python -m services.agent_rag         # :8105
python -m services.orchestrator --gradio  # :8083 (+ Gradio :8084)
python -m services.hitl_dashboard    # :8501
```

## Port map (FA5)

| Service | Port | Framework |
|---------|------|-----------|
| Mock EHR | 8050 | FastAPI |
| Primary MCP Clinical Tools | 8200 | FastMCP |
| Secondary MCP Analytics | 8201 | FastMCP |
| Clinical Extractor | 8100 | LangGraph |
| Clinical Validator | 8101 | LangGraph |
| Clinical Normalizer | 8102 | LangGraph |
| Discharge Monitor | 8103 | Google ADK |
| Summary Generator | 8104 | Google ADK (streaming) |
| Clinical RAG Q&A | 8105 | Agno (streaming) |
| Host Orchestrator | 8083 | Google ADK + Gradio |
| HITL Dashboard | 8501 | Streamlit |

## Pipeline (approved)

```text
Monitor → Extract → Normalize → (HITL-1 soft gaps) → Validate
  → Report → Index FAISS → HITL-2 gate → Summary (if clean)
  → RAG Q&A (anytime after indexing)
```

## Local demo runbook (final acceptance)

No Docker. All URLs are `127.0.0.1` from `.env`.

1. **Setup once:** `./scripts/setup_local.sh` then `source .venv/bin/activate`
2. **Start mesh:** `./scripts/run_lab.sh` → expect `SMOKE OK — 11/11`
3. **Open UI:** HITL http://127.0.0.1:8501 or Gradio http://127.0.0.1:8084
4. **Process patients** (fixture / demo expectations):

| ID | Expect |
|----|--------|
| P1019 / P1023 | Auto summary (green) |
| P1020 | Soft gap (address) but **still auto summary** |
| P1021 | HITL — unpaid bill / soft gaps — **no** auto summary |
| P1022 / P1024 | Hard HITL — allergy contradiction — **no** auto summary |

5. **Automated matrix:** `LLM_MODE=mock RAG_EMBED_MODE=hash pytest -m phase26 -v`
6. **Stop:** `./scripts/stop_lab.sh`

Sign-off: fixture matrix 6/6 green, FA5 ports up, MCP tools registered, runbook usable without containers.

## Repo layout

```text
cap_proj/
├── documentation/          # immutable course starter kit
├── configs/                # rules, prompts, agent_config (Phase 02+)
├── data/                   # input docs, reports, FAISS, HITL feedback
├── services/               # one runnable per FA5 port
├── src/discharge_ai/       # shared library (domain, infra, A2A, guardrails)
├── tests/
├── scripts/
├── docs/phase_explanations/
├── pyproject.toml
└── README.md
```

## Phase explanations

After each roadmap phase is completed and tested, a short plain-English write-up is added under [`docs/phase_explanations/`](docs/phase_explanations/).
