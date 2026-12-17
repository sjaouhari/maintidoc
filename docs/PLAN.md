# MaintiDoc — build plan

Tick a box only when it is **verified** (tests green, `make test` + `make lint` passing, committed).
🧑 = checkpoint that only the user can do. Sources: `docs/brief.pdf` (detailed spec) and the teacher's
newer documents in `docs/sources/` (roadmap with milestones L1.1–L4.7, Activity Part I, course slides),
see DECISIONS D-034. Since 2026-10-22 the plan follows the teacher's four milestones: each version is a
working, demonstrable increment of the same application, with README, run procedure, tests and demo.
Goal set by the user: finish early.

## Done before the restructuring (P0–P6, kept)

- [x] P0 bootstrap: CLAUDE.md, PLAN, DECISIONS, uv + exact pins, settings + secrets from env, schemas,
      Makefile, `.env.example`, Kaggle spike notebook
- [x] P1 synthetic corpus: catalog, 38 French PDFs, 120 photos, manifest, deterministic generation
- [x] P2 livrable 1 (cadrage et architecture) — updated for the V1 stack (L1.1)
- [x] P3 ingestion: PyMuPDF elements with exact ids, OCR fallback, MinIO + Postgres metadata, compose,
      idempotent pipeline, real run in Docker (Qdrant version, being migrated in V1)
- [x] P4 retrieval code: single ACL search function + AST bypass test, RRF, rerankers, metrics, queries
      (Qdrant version, being migrated in V1; real metrics not run yet)
- [x] P5 VLM layer: mock / transformers / remote backends, limits, JSON repair, Kaggle server + notebook
- [x] P6 answering: 4 versioned prompts, deterministic checks + evidence_check, uncertainty policy tests

## 🧑 Open checkpoints

- [ ] A — run `notebooks/kaggle_vlm_spike.ipynb` on a T4 and paste the JSON (7B or 4B)
- [ ] B — review the corpus look and French (non-blocking)
- [ ] C — start the Kaggle VLM server (or Ollama), put URL + key in `.env`
- [ ] Create the Telegram bot with BotFather and put its token in `.env` (before V4)
- [ ] D — run `notebooks/kaggle_reranker_training.ipynb` on a T4, copy the weights to
      `models/reranker-finetuned/`, set its revision and threshold; review the 100 rows of
      `training/reranker/verification_log.csv` (docs/livrables/06_finetuning_v2.md)
- [ ] E — run the 150 scenarios on the full stack (`make eval`, ideally with the real VLM and
      `--judge`), commit the report (docs/livrables/07_evaluation_v4.md §5). The laptop rebooted twice
      while starting the full stack on 2026-12-15: close other applications first (D-057)
- [ ] F — push to GitHub (first CI run: gitleaks, pip-audit), then `git tag v4.0.0` +
      `make release TAG=v4.0.0` — pushed on 2026-12-17, CI run #1 green (both jobs); tag and release
      not done yet

## V1 — Étape 1 : RAG agentique multimodal (L1.1–L1.6 + Activité Partie I)

- [x] LlamaIndex + PGVector migration (D-035): custom LlamaIndex reader on the PyMuPDF engine
      (TextNode / ImageNode, same element ids), embedding adapters (BGE-M3, CLIP, fakes), PGVectorStore
      tables `text_chunks` + `visual_elements` (HNSW cosine), in-memory twin for unit tests, Qdrant removed
- [x] ACL filter as flat LlamaIndex metadata filters (`access_groups` ANY, `model_scope` ANY), values
      re-validated before query (string-built SQL in PGVectorStore), single read path + AST test updated
- [ ] VLM-generated figure descriptions indexed (`figure_description_v1` prompt, cached by image hash +
      model revision; mock locally, real run on Kaggle/Ollama) (Activité §3) — code and tests done
      (D-046); the real run waits for 🧑 C (a real VLM)
- [x] Ollama usable through the OpenAI-compatible `remote` backend (model name setting, docs) (Activité §4)
- [x] Agentic RAG with LangChain/LangGraph: retriever exposed as LangChain tools (text, figures, tables),
      the model chooses the searches within the budget (D-037)
- [x] FastAPI: JWT login, `/v1/ask` (question + optional photo), ACL re-check on page/figure display,
      health (L1.4)
- [x] PDF upload (responsible role, access groups chosen, size/page/format limits) → ingestion (D-040)
- [x] Streamlit minimal in French: login, PDF upload, question + photo, answer with citations and
      document/page/element references (L1.5)
- [x] Real retrieval metrics on val (Recall@5, nDCG@5, MRR@10) in `eval/reports/`
- [x] L1.6 rapport de tests documentaires et d'accès; note technique (Activité §4); L1.1 updated;
      README + run procedure for V1; demo script V1

**Acceptance:** a technical question (text or photo) gets an answer grounded in accessible passages,
with verifiable document/page references; another group's documents never appear.

## V2 — Étape 2 : Fine-tuning (L2.1–L2.6)

- [ ] L2.1 image analysis module demonstrated with the real VLM (Kaggle or Ollama)
- [ ] L2.3 ~1,000 verified triples, 4 hard-negative sources, "negative never contains gold" check,
      splits by model, `verification_log.csv` (100 stratified)
- [ ] L2.4 Kaggle training notebook (fp16, early stopping on val nDCG@5, MLflow, pinned revision),
      versioned adapted reranker
- [ ] L2.5 comparison none / base / adapted (nDCG@5, MRR@10, answer quality) on test, saved whatever the
      outcome
- [x] L2.6 V2 app: text + photo, clarification on ambiguity (unreadable photo, no model while the
      sources cover several models), README + demo (docs/livrables/06, 13)

## V3 — Étape 3 : Orchestration agentique et MCP (L3.1–L3.6)

- [x] L3.2 MCP server (FastMCP, streamable HTTP, own SQLite seeded from the catalog incl. one injection +
      canary), 3 tools with the exact signatures, per-call JWT + group check
- [x] L3.3 MCP client (langchain-mcp-adapters, one per request, user JWT in headers)
- [x] L3.1 LangGraph workflow documented (Postgres checkpointer), budgets, quotas, GPU-seconds cap
- [x] L3.4 ticket drafts; L3.5 `interrupt()` approval bound to user + exact content hash, single-use
      token, idempotency; create_ticket only after approval (D-037)
- [x] Checkpoint encryption + retention purge (brief §9)
- [x] L3.6 end-to-end demo: history → draft → approve / reject / edit
      (docs/livrables/05_orchestration_mcp_v3.md; verified 2026-12-03: 374 unit + security tests,
      11 integration tests on the compose stack, live scenario through the API)

## V4 — Étape 4 : Client Web, Telegram, sécurité et déploiement (L4.1–L4.7)

- [ ] L4.1 Telegram bot (aiogram, D-036): `/start /ask /analyze /history /tickets /create_ticket /approve
      /cancel`, photo upload, account linking by one-time code, every permission checked by the API
      — code done, conversation tested end to end against the API (D-055); live check waits for the
      BotFather token (🧑)
- [x] L4.2 backend with identities (web + Telegram accounts mapped to app users) (D-055,
      tests/security/test_bot_identity.py)
- [ ] L4.3 full Docker Compose + installation guide; versions recorded; tagged images + `make rollback`
      — guide and versions written (docs/livrables/09_deploiement_v4.md); `make release` / `make
      rollback` not run yet (🧑 F)
- [x] L4.4 security suite (all hard rules, injection, access control, approval) + CI (ruff, mypy, tests,
      gitleaks, pip-audit) — suite done, one or more tests per rule incl. a gullible-model injection
      test (docs/livrables/08_securite_v4.md); first CI run green on 2026-12-17 (lint/types/tests job
      and gitleaks/pip-audit job)
- [ ] L4.5 ~150 scenarios (40/30/20/20/20/20), latency, citations, security, resources, GPU time,
      LLM-as-judge groundedness as a complement; report only from `eval/reports/` + MLflow
      — generator, runner, judge, resources, MLflow logging done and tested (D-057); the real run
      waits for 🧑 E
- [x] L4.6 user + technical documentation (French), limits sheet (docs/livrables/10, 11, 12)
- [x] L4.7 demo script + defense checklist (docs/livrables/13_demo_soutenance.md)

## Definition of done

- [ ] `make up && make corpus && make ingest` works from a fresh clone; demo end to end (web + Telegram)
- [x] `make test`, `make test-security`, `make lint` green; CI green (2026-12-17: 428 tests locally,
      CI run #1 green)
- [ ] Evaluation report + reranker comparison in `eval/reports/` and MLflow
- [ ] All French deliverables (L1.1–L4.7, note technique) exist and match reality
