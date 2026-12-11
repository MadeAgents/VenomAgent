# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Small, explicit JSON schema vocabulary for owner-declared event payloads."""
from __future__ import annotations

import math
from typing import Any

_KEYS = {"type", "description", "title", "properties", "required", "additionalProperties",
         "items", "enum", "const", "minimum", "maximum", "minLength", "maxLength",
         "minItems", "maxItems", "anyOf", "oneOf"}
_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


def check_schema(schema: dict, depth: int = 0) -> None:
    if depth > 12 or not isinstance(schema, dict) or schema.keys() - _KEYS:
        raise ValueError("Unsupported event schema; use object/array/primitive types and declared constraints")
    types = schema.get("type", [])
    if isinstance(types, str):
        types = [types]
    if not isinstance(types, list) or any(item not in _TYPES for item in types):
        raise ValueError("Invalid schema type")
    if "type" in schema and not types:
        raise ValueError("schema.type cannot be empty")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("schema.enum must be a non-empty list")
    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and (type(schema[key]) is not int or schema[key] < 0):
            raise ValueError(f"schema.{key} must be a non-negative integer")
    for key in ("minimum", "maximum"):
        if key in schema and (type(schema[key]) not in {int, float} or not math.isfinite(schema[key])):
            raise ValueError(f"schema.{key} must be a finite number")
    if "items" in schema and not isinstance(schema["items"], dict):
        raise ValueError("schema.items must be an object schema")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("schema.properties must be an object")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(key, str) or key not in properties for key in required):
        raise ValueError("schema.required must refer to declared properties")
    for child in properties.values():
        check_schema(child, depth + 1)
    for key in ("items", "additionalProperties"):
        if key in schema and not isinstance(schema[key], bool):
            check_schema(schema[key], depth + 1)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            if not isinstance(schema[key], list) or not schema[key]:
                raise ValueError(f"schema.{key} must be a non-empty list")
            for child in schema[key]:
                check_schema(child, depth + 1)


def validate_value(value: Any, schema: dict, path: str = "data") -> None:
    tests = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "boolean": isinstance(value, bool), "null": value is None,
             "integer": isinstance(value, int) and not isinstance(value, bool),
             "number": isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}
    types = schema.get("type")
    if types is not None and not any(tests.get(item, False) for item in ([types] if isinstance(types, str) else types)):
        raise ValueError(f"{path}: incorrect type")
    if "enum" in schema and value not in schema["enum"] or "const" in schema and value != schema["const"]:
        raise ValueError(f"{path}: value is not allowed")
    for key in ("anyOf", "oneOf"):
        if key in schema:
            matches = 0
            for child in schema[key]:
                try:
                    validate_value(value, child, path)
                    matches += 1
                except ValueError:
                    pass
            if matches == 0 or key == "oneOf" and matches != 1:
                raise ValueError(f"{path}: does not match {key}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            raise ValueError(f"{path}: missing required fields")
        for key, item in value.items():
            child = props.get(key, schema.get("additionalProperties", True))
            if child is False:
                raise ValueError(f"{path}: unknown field {key}")
            if isinstance(child, dict):
                validate_value(item, child, f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            validate_value(item, schema["items"], f"{path}[{index}]")
    for key, length, minimum in (("minLength", isinstance(value, str), True), ("maxLength", isinstance(value, str), False),
                                 ("minItems", isinstance(value, list), True), ("maxItems", isinstance(value, list), False)):
        if key in schema and length and (len(value) < schema[key] if minimum else len(value) > schema[key]):
            raise ValueError(f"{path}: violates {key}")
    if tests["number"]:
        if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path}: outside allowed range")
