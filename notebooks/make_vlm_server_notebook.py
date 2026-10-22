"""Write notebooks/kaggle_vlm_server.ipynb, embedding services/vlm_server/server.py verbatim.

Run again after any change to server.py: a test fails if the notebook's copy differs.
    uv run python notebooks/make_vlm_server_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "services" / "vlm_server" / "server.py"
OUT = ROOT / "notebooks" / "kaggle_vlm_server.ipynb"
CLOUDFLARED_VERSION = "2026.10.3"
CLOUDFLARED_SHA256 = "053b80b0a23031a038fdbf3c073f59f82b8f1f152aa67971d7383ffafc0dbab0"


def md(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


def build() -> dict[str, object]:
    server_source = SERVER.read_text(encoding="utf-8")
    cells = [
        md("""
# MaintiDoc — serveur VLM sur Kaggle (point de contrôle C)

Ce notebook démarre le serveur VLM de MaintiDoc (`services/vlm_server/server.py`, recopié tel quel
ci-dessous) : Qwen2.5-VL-7B en 4 bits sur une T4, derrière une API compatible OpenAI protégée par une
clé. Deux façons de l'utiliser :

- **Mode A — tunnel** (démonstration) : le serveur est exposé par un tunnel Cloudflare temporaire et
  l'application sur votre ordinateur l'appelle (`VLM_BACKEND=remote`).
- **Mode B — sans tunnel** (repli, et évaluation en lot) : tout s'exécute dans ce notebook, rien n'est
  exposé à l'extérieur.

**Conditions d'utilisation — à lire avant le mode A.** Google Colab interdit explicitement les
services web et les proxys distants : n'utilisez pas le mode A sur Colab. Pour Kaggle, lisez vous-même
les conditions d'utilisation et la politique d'usage acceptable (kaggle.com/terms, kaggle.com/aup) :
l'usage doit rester personnel, non commercial et lié à votre projet de data science ; un usage abusif
des GPU peut entraîner la suspension du compte. Limitez le tunnel à la durée de la démonstration et
arrêtez la session ensuite. En cas de doute, utilisez le mode B.

**Préparation (une fois).** Kaggle → *Add-ons* → *Secrets* : créez un secret `VLM_API_KEY` (au moins
16 caractères, par exemple la valeur générée dans votre fichier `.env`). Options de session :
*Accelerator = GPU T4 x2*, *Internet = On*.
"""),
        code("""
%pip install -q "transformers==5.20.2" "accelerate==1.15.0" "bitsandbytes==0.50.2" "fastapi==0.158.2" "uvicorn==0.54.0"
"""),
        code("""
import os

from kaggle_secrets import UserSecretsClient

# The key never appears in the notebook or its outputs.
os.environ["VLM_API_KEY"] = UserSecretsClient().get_secret("VLM_API_KEY")
os.environ["VLM_SERVER_BACKEND"] = "transformers"
os.environ["VLM_MODEL_ID"] = "Qwen/Qwen2.5-VL-7B-Instruct"  # Qwen/Qwen3-VL-4B-Instruct as fallback
os.environ["VLM_MODEL_REVISION"] = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
assert len(os.environ["VLM_API_KEY"]) >= 16, "secret VLM_API_KEY trop court"
"""),
        md(
            "Le fichier ci-dessous est une copie exacte de `services/vlm_server/server.py` (vérifiée par un test)."
        ),
        code("%%writefile server.py\n" + server_source),
        code("""
import subprocess
import time
import urllib.request

server = subprocess.Popen(["python", "server.py"], stdout=open("server.log", "w"), stderr=subprocess.STDOUT)
for _ in range(180):  # model download and loading take a few minutes
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        break
    except OSError:
        time.sleep(5)
print(open("server.log").read()[-2000:])
print(urllib.request.urlopen("http://127.0.0.1:8000/health").read().decode())
"""),
        md("""
## Mode A — tunnel temporaire (démonstration)

Télécharge `cloudflared` (version figée, empreinte SHA-256 vérifiée) et ouvre un tunnel rapide sans
compte. L'adresse affichée change à chaque démarrage. Dans le fichier `.env` de votre ordinateur :
`VLM_BACKEND=remote` et `VLM_REMOTE_URL=https://<adresse affichée>/v1` (et la même `VLM_API_KEY`).
"""),
        code(f"""
import hashlib
import re

url = "https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
urllib.request.urlretrieve(url, "cloudflared")
digest = hashlib.sha256(open("cloudflared", "rb").read()).hexdigest()
assert digest == "{CLOUDFLARED_SHA256}", "empreinte de cloudflared inattendue"
os.chmod("cloudflared", 0o755)
tunnel = subprocess.Popen(["./cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                          stdout=open("tunnel.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    found = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("tunnel.log").read())
    if found:
        break
    time.sleep(2)
print("VLM_REMOTE_URL =", found.group(0) + "/v1" if found else "introuvable : voir tunnel.log")
"""),
        md("""
## Test rapide (mode A ou B)

Appelle le serveur local avec la clé, comme le fera l'application.
"""),
        code("""
import json

body = {"messages": [{"role": "user", "content": "Réponds uniquement par le JSON {\\"ok\\": true}."}],
        "max_tokens": 20}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer " + os.environ["VLM_API_KEY"]})
answer = json.loads(urllib.request.urlopen(req, timeout=120).read())
print(answer["choices"][0]["message"]["content"], answer["maintidoc"])
"""),
        md("""
## Mode B — sans tunnel

Le serveur n'est accessible que depuis ce notebook (`127.0.0.1`). L'évaluation complète (phase P10)
s'exécutera ici en lot avec le backend `transformers`, sans rien exposer. Pour la démonstration, le
repli est l'application locale avec le VLM simulé, plus des sorties réelles enregistrées depuis ce
notebook.

**Fin de session** : arrêtez le tunnel et le serveur, puis la session Kaggle.
"""),
        code("""
for process in ("tunnel", "server"):
    if process in globals():
        globals()[process].terminate()
print("arrêtés")
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    OUT.write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {OUT}")
