# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re

# Match FaceIdentity's public ID contract. The service starts at four padded
# digits (person_0001) and naturally grows to five or more digits after 9999.
# Temporary IDs such as person_temp_xxx remain intentionally invalid.
_PERSON_ID_PATTERN = re.compile(r"^person_\d{4,}$")

BINDING_STATUSES = {"confirmed"}


def is_memory_person_key(value: str) -> bool:
    return is_person_id(value) or bool(re.fullmatch(r'face:[A-Za-z0-9_-]+:person_\d{4,}', str(value or '')))


def reliable_face(face) -> bool:
    get = face.get if isinstance(face, dict) else lambda key, default=None: getattr(face, key, default)
    # Old recorded frames without a status remain readable.
    return get('identity_status', '') in ('', 'confirmed')


def is_person_id(value: str) -> bool:
    return bool(_PERSON_ID_PATTERN.match(str(value or "").strip()))
