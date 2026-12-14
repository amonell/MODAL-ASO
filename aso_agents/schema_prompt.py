"""Lossless sharing of repeated schemas in model-facing instructions."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from typing import Any, Iterator


_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_VALUES = (
    "items", "additionalItems", "additionalProperties", "unevaluatedItems",
    "unevaluatedProperties", "contains", "propertyNames", "not", "if", "then",
    "else", "contentSchema",
)
_SCHEMA_ARRAYS = ("allOf", "anyOf", "oneOf", "prefixItems")
_LOCATION_KEYS = {"$ref", "$dynamicRef", "$recursiveRef", "$id", "id", "$anchor",
                  "$dynamicAnchor", "$recursiveAnchor"}


def schema_nodes(schema: Any) -> Iterator[dict[str, Any]]:
    """Visit schema positions, never literal enum/const/default/example data."""
    if not isinstance(schema, dict):
        return
    yield schema
    for key in _SCHEMA_MAPS:
        values = schema.get(key)
        if isinstance(values, dict):
            for value in values.values():
                yield from schema_nodes(value)
    for key in _SCHEMA_VALUES:
        value = schema.get(key)
        if isinstance(value, list):  # Legacy tuple-form items.
            for item in value:
                yield from schema_nodes(item)
        else:
            yield from schema_nodes(value)
    for key in _SCHEMA_ARRAYS:
        values = schema.get(key)
        if isinstance(values, list):
            for value in values:
                yield from schema_nodes(value)
    dependencies = schema.get("dependencies")
    if isinstance(dependencies, dict):
        for value in dependencies.values():
            if isinstance(value, dict):
                yield from schema_nodes(value)


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _factor_closed_choices(node: dict[str, Any]) -> None:
    """Lift shared requirements out of closed object alternatives without mixing their choices."""
    if set(node) != {"anyOf"} or not isinstance(node["anyOf"], list) or len(node["anyOf"]) < 2:
        return
    choices = node["anyOf"]
    for choice in choices:
        if (not isinstance(choice, dict) or choice.keys() != {"type", "properties", "required", "additionalProperties"}
                or choice["type"] != "object" or choice["additionalProperties"] is not False
                or not isinstance(choice["properties"], dict) or not isinstance(choice["required"], list)
                or choice["properties"].keys() != choices[0]["properties"].keys()
                or choice["required"] != choices[0]["required"]):
            return
    fields = [option["properties"] for option in choices]
    differing = [name for name in fields[0]
                 if len({_encoded(properties[name]) for properties in fields}) > 1]
    # The outer closed schema must declare even fields whose constraints
    # differ. Keep those constraints together inside the same anyOf branch.
    combined = {
        "type": "object", "additionalProperties": False, "required": choices[0]["required"],
        "properties": {k: {} if k in differing else v for k, v in fields[0].items()},
    }
    if differing:
        combined["anyOf"] = [{"properties": {k: props[k] for k in differing}} for props in fields]
    if len(_encoded(combined)) < len(_encoded(node)):
        node.clear()
        node.update(combined)


def compact_audit_input(text: str) -> str:
    """Remove structural whitespace from either generated audit format."""
    prefix, separator, body = text.rpartition("\n\n")
    if not separator or not body.startswith("{"):
        return text
    try:
        obj = json.loads(body)
        if not isinstance(obj, dict) or not {"evidence_sources", "current_request_envelope"} <= obj.keys():
            return text
        # The main audit uses json.dumps with default separators. Older
        # prompts used indent=2. Require an exact round trip to avoid changing
        # source quotes, duplicate keys or an appended correction message.
        indent = 2 if body.startswith("{\n") else None
        if json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False) != body:
            return text
    except ValueError:
        return text
    return prefix + separator + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def compact_schema_for_prompt(schema: dict[str, Any], *, share_choices: bool = False) -> dict[str, Any]:
    """Represent identical large enum schemas once, without dropping any value.

    This changes only the model-facing representation. Callers continue to
    validate against the original canonical schema. Schemas with existing
    references or resource/anchor scopes remain unchanged, avoiding changes to
    their reference resolution. Closed object branches can also share identical
    parent fields and repeated closed records. Literal values in examples and
    other annotations stay in place.
    """
    result = deepcopy(schema)
    nodes = list(schema_nodes(result))
    if any(_LOCATION_KEYS.intersection(node) for node in nodes):
        return result
    if "$defs" in result and not isinstance(result["$defs"], dict):
        return result
    if share_choices:
        # Repeated Python objects can occur in both schema and literal positions.
        # Give each JSON occurrence its own copy before rewriting any of them.
        result = json.loads(json.dumps(result, ensure_ascii=False))
        nodes = list(schema_nodes(result))
        for node in reversed(nodes):
            _factor_closed_choices(node)
        nodes = list(schema_nodes(result))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        if set(node) == {"type", "enum"} and isinstance(node["enum"], list):
            groups[_encoded(node)].append(node)

    definitions = deepcopy(result.get("$defs", {}))

    def share(copies, prefix):
        if len(copies) < 2:
            return
        encoded = _encoded(copies[0])
        name = prefix + hashlib.sha256(encoded.encode()).hexdigest()[:16]
        suffix = 0
        base = name
        while name in definitions:
            suffix += 1
            name = f"{base}_{suffix}"
        reference = {"$ref": f"#/$defs/{name}"}
        # Sharing is worthwhile only if definitions and references reduce the
        # complete serialization. Small repeated enums stay inline.
        cost = len(encoded) + len(_encoded(name)) + 2 + len(_encoded(reference)) * len(copies)
        if cost >= len(encoded) * len(copies):
            return
        definitions[name] = deepcopy(copies[0])
        for node in copies:
            node.clear()
            node.update(reference)

    for _, copies in sorted(groups.items()):
        share(copies, "shared_enum_")
    if share_choices:
        # Process children first so a lifted parent retains every nested
        # constraint and can refer to an already shared child.
        groups.clear()
        for node in schema_nodes(result):
            if node.get("type") == "object" and node.get("additionalProperties") is False:
                groups[_encoded(node)].append(node)
        for _, copies in sorted(groups.items(), key=lambda pair: (len(pair[0]), pair[0])):
            share(copies, "shared_object_")
    if len(definitions) == len(result.get("$defs", {})):
        return result
    # Retain changes to any original definitions visited above, then add only
    # the newly created shared schemas.
    original_names = set(result.get("$defs", {}))
    result.setdefault("$defs", {}).update({key: value for key, value in definitions.items()
                                          if key not in original_names})
    return result if len(_encoded(result)) < len(_encoded(schema)) else deepcopy(schema)
