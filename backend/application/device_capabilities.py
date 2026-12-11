# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Resolve deployment media roles without importing device implementations."""
from config.connection_defaults import default_capabilities, profile_policy
from config import load_project_config


def media_capabilities(identity, declaration=None):
    values = default_capabilities(identity)
    # These deployment profiles combine phone perception with a separate body.
    # A body's declaration cannot silently take over the phone's media roles.
    if declaration is not None and not profile_policy(identity).get("preserve_media_roles", False):
        values.update(declaration.perception_map)
        values.update(declaration.output_map)
    explicit = (load_project_config().get("embodiment") or {}).get("capabilities")
    if explicit:
        values = {key: str(value) for key, value in explicit.items()
                  if key.startswith(("perception.", "output."))}
    return values
