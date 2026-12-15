"""Memory and CPU of the MaintiDoc containers, sampled once right after an evaluation run.

`make eval` runs it on the host after the scenarios (the evaluation itself runs in a container,
which cannot see the others). The sample is added to the latest scenarios report as
resources.json and a section of report.md. One sample after the run, not a peak: the report says so.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from typing import Any

from maintidoc.config import REPO_ROOT

PROJECT_PREFIX = "maintidoc-"


def parse_stats(lines: list[str]) -> list[dict[str, str]]:
    """`docker stats --format "{{json .}}"` lines -> rows of the MaintiDoc containers."""
    rows = []
    for line in lines:
        if not line.strip():
            continue
        stat: dict[str, Any] = json.loads(line)
        if stat["Name"].startswith(PROJECT_PREFIX):
            rows.append(
                {
                    "container": stat["Name"],
                    "memory": stat["MemUsage"],
                    "memory_percent": stat["MemPerc"],
                    "cpu_percent": stat["CPUPerc"],
                }
            )
    return sorted(rows, key=lambda r: r["container"])


def docker_stats() -> list[dict[str, str]]:
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}"],  # noqa: S607 (fixed command)
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return parse_stats(result.stdout.splitlines())


def markdown_section(rows: list[dict[str, str]], sampled_at: str) -> str:
    lines = [
        "",
        "## Ressources (docker stats)",
        "",
        f"Un relevé juste après la série ({sampled_at}) : mémoire à cet instant, pas un pic.",
        "",
        "| Conteneur | Mémoire | % mémoire | % CPU |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r['container']} | {r['memory']} | {r['memory_percent']} | {r['cpu_percent']} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    reports = sorted((REPO_ROOT / "eval" / "reports").glob("*-scenarios"))
    if not reports:
        print("Aucun rapport de scénarios : lancez d'abord l'évaluation.")
        return 1
    out = reports[-1]
    sampled_at = datetime.now().isoformat(timespec="seconds")
    rows = docker_stats()
    (out / "resources.json").write_text(
        json.dumps({"sampled_at": sampled_at, "containers": rows}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (out / "report.md").open("a", encoding="utf-8", newline="\n") as report:
        report.write(markdown_section(rows, sampled_at))
    print(f"Ressources ajoutées à {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
