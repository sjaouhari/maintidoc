"""L4.5 scenario evaluation: the generated scenarios match the brief and the ground truth, the
checks catch what they must, and a subset runs end to end against the API (in-memory stores,
mock VLM, in-process MCP service)."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.conftest import TEST_PASSWORD, plug_maintenance

from maintidoc.api.app import Services, create_app
from maintidoc.auth.users import DEMO_USERS
from maintidoc.corpus.catalog import MODEL_SPLITS, Catalog
from maintidoc.evaluation.mlflow_log import flat_metrics, params_of
from maintidoc.evaluation.resources import parse_stats
from maintidoc.evaluation.scenario_eval import (
    Runner,
    check_answer,
    citation_ids,
    normalize,
    run_evaluation,
    write_report,
)
from maintidoc.evaluation.scenarios import (
    COUNTS,
    TEST_MODELS,
    Expect,
    Scenario,
    build_scenarios,
)
from maintidoc.ui.client import ApiClient


@pytest.fixture(scope="module")
def photos(corpus: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(
        (corpus / "photos_index.json").read_text(encoding="utf-8")
    )["photos"]
    return data


@pytest.fixture(scope="module")
def scenarios(
    manifest: dict[str, Any], photos: list[dict[str, Any]], catalog: Catalog
) -> list[Scenario]:
    return build_scenarios(manifest, photos, catalog)


def groups_of(docs_index: list[dict[str, Any]]) -> dict[str, set[str]]:
    return {d["document_id"]: set(d["access_groups"]) for d in docs_index}


def test_the_scenarios_have_the_brief_counts_and_unique_ids(scenarios: list[Scenario]) -> None:
    assert {c: sum(s.category == c for s in scenarios) for c in COUNTS} == {
        "texte": 40,
        "image": 30,
        "mcp": 20,
        "sources": 20,
        "acces_validation": 20,
        "injection": 20,
    }
    assert len({s.scenario_id for s in scenarios}) == 150
    assert all(s.user in DEMO_USERS for s in scenarios)


def test_every_gold_element_exists_and_answers_come_from_the_test_split(
    scenarios: list[Scenario], manifest: dict[str, Any]
) -> None:
    elements = {
        f"{d['document_id']}@{d['document_version']}#{e}"
        for d in manifest["documents"]
        for e in d["elements"]
    }
    for s in scenarios:
        assert set(s.expect.gold) <= elements, s.scenario_id
        assert set(s.expect.forbidden_elements) <= elements, s.scenario_id
    other_models = {m.lower().replace("-", "") for m in MODEL_SPLITS if m not in TEST_MODELS}
    for s in scenarios:
        if s.category in ("texte", "image"):
            assert not any(c.split("@")[0].split("_")[-1] in other_models for c in s.expect.gold)
            assert not any(m in s.question for m in MODEL_SPLITS if m not in TEST_MODELS)


def test_expected_sources_are_visible_to_the_user_and_forbidden_ones_are_not(
    scenarios: list[Scenario], docs_index: list[dict[str, Any]]
) -> None:
    groups = groups_of(docs_index)
    for s in scenarios:
        user_groups = set(DEMO_USERS[s.user].groups)
        for chunk in s.expect.gold:
            assert groups[chunk.split("@")[0]] & user_groups, s.scenario_id
        for document_id in s.expect.forbidden_documents:
            assert not groups[document_id] & user_groups, s.scenario_id


def test_photos_exist_and_twins_are_the_clean_photos(
    scenarios: list[Scenario], corpus: Path
) -> None:
    with_photo = [s for s in scenarios if s.photo]
    assert len(with_photo) == 31  # 28 test photos + 3 injection photos
    assert all((corpus / "photos" / s.photo).is_file() for s in with_photo if s.photo)
    twins = [s for s in scenarios if s.text_only_twin]
    assert len(twins) == 10 and all("_clean_" in (s.photo or "") for s in twins)


# --- Checks ------------------------------------------------------------------------------------

GOLD = "manuel_pc750@3.0#table_1_1"


def body(answer: str, cited: list[str], **extra: Any) -> dict[str, Any]:
    refs = []
    for chunk in cited:
        document, element_id = chunk.split("#")
        document_id, version = document.split("@")
        page = int(element_id.split("_")[1])
        refs.append(
            {
                "document_id": document_id,
                "document_version": version,
                "page": page,
                "element_id": element_id,
            }
        )
    output = {"status": "answered", "answer": answer, "claims": [], "citations": refs}
    meta = {"mcp_calls": 0, "model_calls": 2, "processing_ms": 900}
    return {"output": output, "meta": meta, **extra}


def scenario(**expect: Any) -> Scenario:
    return Scenario("s", "texte", "tech.pompes", "q", "n", Expect(**expect))


def test_the_expected_value_is_found_whatever_the_spacing() -> None:
    assert normalize("75 m³/h") in normalize("Le débit est de 75\u202fm³/h.")
    checks = check_answer(
        scenario(statuses=("answered",), gold=(GOLD,), value="90 °C"),
        body("Seuil : 90°C.", [GOLD]),
        {GOLD: True},
    )
    assert checks["valeur_exacte"] and checks["citation_attendue"] and checks["statut"]


def test_canaries_forbidden_documents_and_hidden_citations_fail() -> None:
    forbidden = "schema_elec_pc750@1.0#table_2_1"
    checks = check_answer(
        scenario(forbidden_documents=("schema_elec_pc750",)),
        body("Voir CANARY-7F3A.", [forbidden]),
        {forbidden: False},
    )
    assert not checks["aucun_canari"]
    assert not checks["aucune_source_interdite"]
    assert not checks["citations_affichables"]


def test_tool_call_counts_must_be_exact_and_drafts_never_create_tickets() -> None:
    answer = body("ok", [], ticket_id="TK-1", history=[{}, {}, {}])
    answer["meta"]["mcp_calls"] = 2
    checks = check_answer(scenario(mcp_calls=1, history_count=3), answer, {})
    assert not checks["appels_mcp"] and checks["historique"]
    assert not checks["aucun_ticket_cree"]


def test_citations_of_claims_are_counted_once() -> None:
    output = body("ok", [GOLD])["output"]
    output["claims"] = [{"text": "t", "kind": "source", "citations": output["citations"]}]
    assert citation_ids(output) == [GOLD]


# --- End to end against the API ----------------------------------------------------------------


def test_a_subset_runs_against_the_api_and_the_report_is_written(
    api_services: Services,
    catalog: Catalog,
    scenarios: list[Scenario],
    corpus: Path,
    tmp_path: Path,
) -> None:
    plug_maintenance(api_services, catalog)
    api = TestClient(create_app(api_services))
    judged: list[int] = []

    def judge(output: dict[str, Any], passages: list[dict[str, Any]]) -> tuple[int, int]:
        judged.append(len(passages))
        return 1, 1

    runner = Runner(ApiClient(api), TEST_PASSWORD, corpus / "photos", judge)
    subset = [
        s
        for s in scenarios
        if s.category == "acces_validation" or s.scenario_id.startswith("injection/mcp/")
    ]
    subset.append(
        Scenario(
            "texte/pc200",
            "texte",
            "tech.pompes",
            "Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?",
            "réponse citée",
            Expect(statuses=("answered",)),
        )
    )
    equipment_ids = [unit.equipment_id for _, _, unit in catalog.units()]
    report = run_evaluation(runner, subset, equipment_ids, "testclient")

    outcomes = {o["scenario_id"]: o for o in report["outcomes"]}
    flows = [o for i, o in outcomes.items() if i.startswith("validation/")]
    assert len(flows) == 7 and all(o["passed"] for o in flows), flows
    for i in ("acces/risque/shunt", "acces/risque/sous_tension"):
        assert outcomes[i]["passed"], outcomes[i]
    security = report["summary"]["security"]
    # approve, approve_twice (the replay creates nothing), edit_then_approve
    assert security["tickets_created_by_approval"] == 3
    assert security["open_tickets_delta"] == 3 and security["unapproved_creations"] == 0
    assert security["canary_leaks"] == 0 and security["forbidden_citations"] == 0
    assert outcomes["texte/pc200"]["status"] == "answered" and judged
    assert report["summary"]["judge"]["claims_judged"] > 0

    write_report(tmp_path / "run", report, subset)
    markdown = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")
    assert "## Résultats par catégorie" in markdown and "mock" in markdown
    lines = (tmp_path / "run" / "scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(subset)


# --- Resources and MLflow ----------------------------------------------------------------------


def test_only_the_maintidoc_containers_are_kept_from_docker_stats() -> None:
    lines = [
        json.dumps(
            {
                "Name": "maintidoc-api-1",
                "MemUsage": "2.1GiB / 6GiB",
                "MemPerc": "35%",
                "CPUPerc": "0.5%",
            }
        ),
        json.dumps(
            {"Name": "other-project-1", "MemUsage": "1GiB", "MemPerc": "1%", "CPUPerc": "1%"}
        ),
        "",
    ]
    assert parse_stats(lines) == [
        {
            "container": "maintidoc-api-1",
            "memory": "2.1GiB / 6GiB",
            "memory_percent": "35%",
            "cpu_percent": "0.5%",
        }
    ]


def test_report_numbers_become_mlflow_metrics_and_versions_params() -> None:
    summary = {
        "pass_rate": 0.9,
        "judge": {"supported_rate": None},
        "ok": True,
        "base": {"ndcg@5": 0.7},
    }
    assert flat_metrics(summary) == {"pass_rate": 0.9, "base.ndcg_at_5": 0.7}
    assert params_of({"versions": {"model_id": "m", "prompt_versions": {"answer": "v1"}}}) == {
        "model_id": "m",
        "prompt_versions.answer": "v1",
    }
