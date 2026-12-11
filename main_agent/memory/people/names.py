# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Searchable person names taken from the FaceIdentity gallery; names never create identities."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from typing import Any

from pypinyin import Style, lazy_pinyin

from main_agent.memory.people.keys import is_person_id

# A name typed in the FaceIdentity admin page, or one the agent recorded after a
# clear self-introduction, may resolve a search on its own. Other sources only
# produce suggestions.
TRUSTED_NAME_SOURCES = frozenset({"manual", "agent_inferred"})
_PLACEHOLDERS = frozenset({"", "访客", "陌生人", "待确认", "unknown", "visitor"})


def normalize_name(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", str(value or "")).casefold().split())


def pinyin_key(value: str) -> str:
    name = normalize_name(value)
    return "|".join(lazy_pinyin(name, style=Style.NORMAL, errors="default")) if name else ""


def _valid_name(value: str) -> bool:
    name = normalize_name(value)
    return bool(name and name not in _PLACEHOLDERS and not name.startswith("person_"))


class PersonNameIndex:
    """In-memory ``name -> person_id`` lookup rebuilt from FaceIdentity identities."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._rows)

    def replace(self, identities: Iterable[dict[str, Any]]) -> None:
        """Rebuild from ``[{person_id, display_name, name_source, is_temporary}, ...]``."""
        rows: dict[str, dict[str, Any]] = {}
        for identity in identities:
            person_id = str(identity.get("person_id") or "").strip()
            name = str(identity.get("display_name") or "").strip()
            if not is_person_id(person_id) or identity.get("is_temporary") or not _valid_name(name):
                continue
            rows[person_id] = {
                "person_id": person_id, "name": name, "normalized": normalize_name(name),
                "pinyin": pinyin_key(name),
                "trusted": str(identity.get("name_source") or "") in TRUSTED_NAME_SOURCES,
            }
        self._rows = rows

    def resolve(self, value: str) -> dict[str, Any]:
        value = str(value or "").strip()
        if is_person_id(value):
            return {"status": "resolved", "subject_id": value,
                    "matched_name": self._rows.get(value, {}).get("name", ""), "match_type": "person_id"}
        normalized = normalize_name(value)
        if not _valid_name(normalized):
            return {"status": "unresolved", "candidates": []}
        rows = [row for row in self._rows.values() if row["normalized"] == normalized]
        match_type = "exact"
        if not rows:
            key = pinyin_key(normalized)
            # A different written surname is a suggestion, not an automatic correction.
            rows = [row for row in self._rows.values()
                    if row["pinyin"] == key and row["normalized"][:1] == normalized[:1]]
            match_type = "homophone"
        found = [{"subject_id": row["person_id"], "matched_name": row["name"], "trusted": row["trusted"]}
                 for row in rows]
        if len(found) == 1 and found[0]["trusted"]:
            return {"status": "resolved", "subject_id": found[0]["subject_id"],
                    "matched_name": found[0]["matched_name"], "match_type": match_type,
                    "input_name": value}
        return {"status": "ambiguous" if found else "unresolved",
                "match_type": match_type, "input_name": value, "candidates": found[:5]}
