# MaintiDoc — build plan

Tick a box only when it is **verified** (tests green, `make test` + `make lint` passing, committed).
Items marked *(brief §x)* come from the brief but were missing from the original prompt (see
DECISIONS D-008). 🧑 = checkpoint that only the user can do.

## P0 — Bootstrap

- [x] `CLAUDE.md`, `docs/PLAN.md`, `docs/DECISIONS.md`
- [x] Repo layout (packages + test folders), `git init`, `.gitignore` (generated data, `.env`, weights, brief)
- [x] `pyproject.toml`: Python 3.11, exact pins verified on PyPI, `uv.lock` committed
- [x] `configs/settings.yaml` (model ids, pinned revisions, licenses; no secrets) + `config.py` loader
      (env overrides allowlist, secrets from env only)
- [x] `schemas.py`: every contract of prompt §5.5 + validators, with unit tests
- [x] `Makefile` with all targets (`up down corpus ingest test test-security lint eval rollback`);
      targets become functional in their phase
- [x] `.env.example`
- [x] `notebooks/kaggle_vlm_spike.ipynb`: Qwen2.5-VL-7B 4-bit on a T4, one image question, prints load
      time, latency, peak GPU memory (+ optional Qwen3-VL-4B section)
- [x] `make test` + `make lint` green, commit, French summary

**Acceptance:** fresh `uv sync` works; schemas reject every invalid case listed in prompt §5.5; settings
load and validate; unit tests run with sockets blocked.

## 🧑 Checkpoint A — VLM spike on Kaggle

- [ ] User runs the spike notebook and pastes the printed JSON
- [ ] Numbers recorded in DECISIONS; keep the 7B or switch to the 4B fallback

## P1 — Catalog + corpus

- [x] `data/catalog/*.yaml`: 2 families × 4 models; specs, panel indicators, ≥ 6 alarms/model (code,
      indicator, state, meaning, causes, actions, procedure ref), ≥ 4 procedures/model, 16 units
- [x] Hard negatives by design (same indicator, different threshold per model); every alarm has a unique,
      checkable value
- [x] Deterministic generator (fixed seed): 38 French PDFs (32 per-model + `securite_generale`,
      `consignation`, `depannage_cv75` v1.0 superseded, `note_technique_pc350` contradiction,
      `note_service_injection` with brief sentence + canary, `fiche_intervention_scan` without text layer
      and an OCR-only injection in a figure)
- [x] ~120 panel photos (clean, blur, dark, occluded_plate, perspective, out_of_scope, injection) + label JSON
- [x] `data/generated/manifest.json` (fact → document, version, page, element) + `docs_index.yaml`
- [x] Tests: same seed → same checksums; every alarm in the manifest; scanned doc has no text layer;
      38 PDFs; photo labels match variants
- [x] Show the user 2 pages + 3 photo variants

**Acceptance:** `make corpus` builds everything deterministically from a clean checkout.

## 🧑 Checkpoint B — corpus review

- [ ] User reviews the look and the French of the corpus
      *(2026-10-21: user asked to continue without blocking; feedback will be applied when it comes)*

## P2 — Livrable 1 (cadrage et architecture)

- [x] `docs/livrables/01_cadrage_architecture.md`: objectives, scope, users, corpus, Mermaid diagrams
      (architecture, data flow, LangGraph), risk table, planning, solo-scale adjustments — consistent with
      DECISIONS, no claimed results

## P3 — Ingestion

- [ ] `docker-compose.yml` with qdrant, postgres, minio + healthchecks (modest memory)
- [ ] PyMuPDF elements: `page_{n}`, `para_{page}_{n}` (merged by heading), `table_{page}_{n}` (Markdown),
      `figure_{page}_{n}` (crop + caption + OCR text)
- [ ] OCR fallback (< 50 chars → Tesseract `fra` 300 dpi, `source="ocr"`) works on the scanned doc
- [ ] MinIO (originals, pages, figures), Postgres (metadata), Qdrant `text_chunks` + `visual_elements`
      with payload indexes on `access_groups`, `equipment_models`, `doc_status`
- [ ] `index_manifest.json` with `index_version`; idempotent re-run; `EMBEDDER=fake`
- [ ] Tests (unit + integration)

## P4 — Retrieval

- [ ] Single search function that always applies `access_groups ∈ user.groups` + test that fails on bypass
- [ ] Model hard-filter, query building, 3 candidate lists, RRF k=60, rerank, threshold calibrated on val,
      `insufficient_evidence`, superseded fallback flagged, reranker `none | base | finetuned`
- [ ] First Recall@5 / nDCG@5 / MRR@10 on val saved in `eval/reports/`; 10 worst queries listed

## P5 — VLM layer

- [ ] `VLMBackend` protocol + `mock` (scripted fixtures), `transformers`, `remote` backends
- [ ] Limits (images, size, format, max_pixels, max_new_tokens, context) enforced; JSON extract + one repair
- [ ] `services/vlm_server/` (API key) + `notebooks/kaggle_vlm_server.ipynb` + tunnel (terms checked) +
      documented in-notebook fallback
- [ ] Tests without a GPU

## 🧑 Checkpoint C — Kaggle VLM server

- [ ] User starts the server, puts URL + key in `.env`; smoke test from the laptop passes

## P6 — Answering

- [ ] 4 prompts (`visual_analysis_v1`, `answer_v1`, `evidence_check_v1`, `ticket_draft_v1`) + registry
- [ ] Deterministic verification + `evidence_check`; retry once then downgrade
- [ ] Every row of the uncertainty policy tested with mock fixtures
- [ ] Explicit context budget *(brief §9)*
- [ ] 10 real outputs shown to the user

## P7 — MCP server

- [ ] FastMCP streamable HTTP, own SQLite DB seeded from the catalog (16 units, ~60 interventions incl.
      one injection + canary, ~8 open tickets, technician aliases)
- [ ] 3 tools with exact brief signatures; per-call JWT + group check
- [ ] Shared approval-token module; every rejection case + replay tested through a real MCP client

## P8 — Agent graph

- [ ] Full LangGraph graph with Postgres checkpointer; side-effect-free `human_approval`; edit → re-approval
- [ ] Per-request MCP client carrying the user JWT; graph nodes decide tool calls
- [ ] Budgets (`agent/budgets.py`): each breach tested; per-user quotas + daily GPU-seconds cap *(brief §9)*
- [ ] Checkpoints/run log: encryption at rest + defined retention with purge *(brief §9 données personnelles)*
- [ ] `RunMeta`; end-to-end approve / reject / edit tests

## P9 — API + UI

- [ ] All endpoints (auth, ask, approvals, ACL-checked page/figure images, runs, health); quotas → 429
- [ ] Streamlit UI in French incl. approval panel, « Détails techniques », Ops page (latency, errors,
      access denials, budget breaches, consumption *(brief §11)*)
- [ ] api + ui in compose; demo steps 1–4 work by hand; click-path given to the user

## P10 — Evaluation

- [ ] 150 scenarios with exact category counts (40/30/20/20/20/20), split, test templates ≠ train templates
- [ ] All metrics incl. text-only ablation, GPU time *(brief §10)*; report in `eval/reports/<ts>/` + MLflow
- [ ] Full run on the real VLM; `eval/reports/manual_review.csv` (≥ 30 answers) for the user

## P11 — Reranker fine-tuning

- [ ] ~1,000 triples, 4 hard-negative sources, automatic "negative never contains gold" check,
      splits by model (negatives kept within split), `verification_log.csv` (100 stratified)
- [ ] Kaggle training notebook (fp16, early stopping on val nDCG@5, MLflow, pinned revision)
- [ ] Three-way comparison (none / base / fine-tuned) on test, saved whatever the outcome

## 🧑 Checkpoint D — user work

- [ ] User fills `manual_review.csv` and `verification_log.csv`
- [ ] User runs training + the long eval on Kaggle

## P12 — Security suite

- [ ] `make test-security` green, covering all 9 hard rules and the listed cases (cross-group leaks, direct
      MCP wrong group, every token rejection + replay, brief injection verbatim, canary across docs / OCR /
      MCP / photos, egress blocking, content-free logs); gaps fixed and noted

## P13 — MLOps

- [ ] Full compose (qdrant, postgres, minio, mlflow, mcp, api, ui) with healthchecks, CPU-only torch
- [ ] GitHub Actions: ruff + mypy, unit + security tests (mock VLM, fake embedder), gitleaks + pip-audit
- [ ] Versions recorded everywhere (corpus, index, prompts, reranker, VLM); tagged images + `make rollback`
- [ ] Fresh-clone test using only the README

## P14 — Deliverables

- [ ] `README.md` (French), `docs/livrables/04_rapport_evaluation.md` (only from `eval/reports/`),
      `05_fiche_limites.md` (incl. AGPL PyMuPDF/MinIO, CLIP model-card scope), `06_scenario_demo.md`
- [ ] Defense-day checklist for the user

## Definition of done

- [ ] `make up && make corpus && make ingest` works from a fresh clone; demo end to end with the remote VLM
- [ ] `make test`, `make test-security`, `make lint` green; CI green
- [ ] Full 150-scenario eval report + reranker comparison in `eval/reports/` and MLflow
- [ ] All French deliverables exist and match reality
- [ ] Every box above ticked
