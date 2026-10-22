"""The Kaggle server notebook embeds services/vlm_server/server.py without any difference."""

import json

from maintidoc.config import REPO_ROOT


def test_notebook_embeds_the_current_server() -> None:
    notebook = json.loads(
        (REPO_ROOT / "notebooks" / "kaggle_vlm_server.ipynb").read_text(encoding="utf-8")
    )
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    embedded = next(c for c in cells if c.startswith("%%writefile server.py\n"))
    server = (REPO_ROOT / "services" / "vlm_server" / "server.py").read_text(encoding="utf-8")
    # Notebook cells carry no final newline: compare the code without trailing newlines.
    copy = embedded.removeprefix("%%writefile server.py\n").rstrip("\n")
    assert copy == server.rstrip("\n"), "run: uv run python notebooks/make_vlm_server_notebook.py"


def test_notebook_reads_the_key_from_kaggle_secrets() -> None:
    text = (REPO_ROOT / "notebooks" / "kaggle_vlm_server.ipynb").read_text(encoding="utf-8")
    assert "UserSecretsClient" in text and "VLM_API_KEY" in text
    assert "trycloudflare" in text and "sha256" in text
