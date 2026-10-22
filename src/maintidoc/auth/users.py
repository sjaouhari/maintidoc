"""Fictional demo users and their access groups."""

from __future__ import annotations

from maintidoc.schemas import User

DEMO_USERS: dict[str, User] = {
    "tech.pompes": User(
        user_id="tech.pompes",
        display_name="Technicien pompes (démo)",
        role="technicien",
        groups=["maint_pompes"],
    ),
    "tech.compresseurs": User(
        user_id="tech.compresseurs",
        display_name="Technicien compresseurs (démo)",
        role="technicien",
        groups=["maint_compresseurs"],
    ),
    "resp.maintenance": User(
        user_id="resp.maintenance",
        display_name="Responsable de maintenance (démo)",
        role="responsable",
        groups=["maint_pompes", "maint_compresseurs", "habilitation_electrique"],
    ),
}

FAMILY_USERS = {"pompes": "tech.pompes", "compresseurs": "tech.compresseurs"}
