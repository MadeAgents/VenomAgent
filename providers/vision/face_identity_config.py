# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Select one configured FaceIdentity service for every client transport."""
from __future__ import annotations

from config import load_face_identity_service_config


def face_identity_url(*, websocket: bool = False) -> str:
    # The stream client converts this shared base URL to ws(s) and appends its
    # V2 route. Keeping one URL prevents HTTP and stream from drifting.
    _ = websocket
    return load_face_identity_service_config().url
