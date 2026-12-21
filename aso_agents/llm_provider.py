"""Provider-neutral configuration and transport for LLM Responses calls."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from contextlib import ExitStack, nullcontext
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from openai import OpenAI, Timeout

from aso_agents.evaluation_cost import generation_budget
from aso_agents.provider_progress import capacity_rejection, concurrent_turn
from aso_agents.review_limits import before_model_request, check_wait, check_wave, idle_timeout, remaining_wait
from aso_agents.model_defaults import (
    DEFAULT_ANTHROPIC_MODEL, DEFAULT_MODEL, DEFAULT_SMALL_MODEL, DEFAULT_OPENROUTER_MODEL, DEFAULT_PROVIDER,
    RoleOutputLimit, provider_retry_count, uses_deepseek,
)
from aso_agents.provider_recovery import (
    LENGTH_CODES, REJECTION_CODES, TRANSIENT_CODES, endpoint_limits, fit_context, interrupt,
    provider_diagnostics, request_compact_completion, set_output_allowance, transport_interruption,
    unconfirmed_response,
)
from aso_agents.structured_stream import consume_guarded_response, root_array_constraints
from aso_agents.resource_limits import acquire_resource, defer_resource, resource_cooldown_seconds, scoped_resource_name
from aso_agents.llm_transport import (
    TransportRetryPolicy,
    anthropic_request_diagnostic,
    avoid_failed_provider,
    capacity_refusal_id,
    openrouter_credit_error_hint,
    reservation_retry_delay,
    retryable_transport_error,
    transport_error_details,
)


_OPENAI_BASE_URL = "https://api.openai.com/v1"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Agentic OpenRouter runs make several large, serial Responses calls and can
# briefly cross an upstream rolling rate window.  The SDK backs retries off to
# eight seconds, so twelve attempts cover a full minute-scale reset window.
_OPENROUTER_MAX_RETRIES = 12
_OPENROUTER_DEFAULT_PROVIDER_SORT = "throughput"
_OPENROUTER_PROVIDER_SORTS = frozenset(
    {"balanced", "price", "throughput", "latency"}
)
_OPENROUTER_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_OPENROUTER_STRUCTURED_OUTPUT_MODES = frozenset({"json_object", "json_schema"})
_OPENROUTER_DEFAULT_STRUCTURED_OUTPUT_MODE = "json_object"
_OPENROUTER_MODEL_ID = re.compile(
    r"[~@]?[A-Za-z0-9][A-Za-z0-9_.:@+~-]*/[A-Za-z0-9][A-Za-z0-9_.:@/+~-]*\Z"
)

_MODEL_NAMES: dict[str, dict[str, str]] = {
    "anthropic": dict.fromkeys((DEFAULT_MODEL, DEFAULT_SMALL_MODEL, "gpt-5.2-2025-12-11",
                               "gpt-5-mini-2025-08-07"), DEFAULT_ANTHROPIC_MODEL),
    "openai": {
        DEFAULT_MODEL: "gpt-5.2-2025-12-11",
        DEFAULT_SMALL_MODEL: "gpt-5-mini-2025-08-07",
        "gpt-5.2-2025-12-11": "gpt-5.2-2025-12-11",
        "gpt-5-mini-2025-08-07": "gpt-5-mini-2025-08-07",
    },
    "openrouter": {
        DEFAULT_MODEL: DEFAULT_OPENROUTER_MODEL,
        DEFAULT_SMALL_MODEL: DEFAULT_OPENROUTER_MODEL,
        "gpt-5.2-2025-12-11": "openai/gpt-5.2",
        "gpt-5-mini-2025-08-07": "openai/gpt-5-mini",
    },
}

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_CREDENTIAL_FINGERPRINT_KEY = secrets.token_bytes(32)
_ClientCacheKey = tuple[
    str,
    str,
    tuple[tuple[str, str], ...],
    float | None,
    int | None,
    bool,
    bool,
    bytes,
]
_CLIENT_CACHE: dict[_ClientCacheKey, Any] = {}
_CLIENT_CACHE_LOCK = threading.Lock()


class TransientGenerationError(RuntimeError):
    """The provider explicitly reported a temporary failure before returning a generation."""


class ProviderRefusalError(RuntimeError):
    """A terminal refusal with the provider's public accounting fields."""

    def __init__(self, message, response):
        super().__init__(message)
        self.receipt = {key: response.get(key) for key in ("id", "model", "usage")}
        self.receipt["status"] = "refused"


@dataclass(frozen=True)
class ProviderConfig:
    """Resolved settings for one supported LLM provider."""

    name: Literal["openai", "openrouter", "anthropic"]
    api_key: str = field(repr=False)
    base_url: str
    default_headers: dict[str, str]
    continuation_mode: Literal["previous_response_id", "stateless"]
    provider_preferences: dict[str, Any]
    model_override: str | None = None
    reasoning_effort_override: str | None = None
    max_output_tokens_cap: int | None = None
    request_timeout_seconds: float | None = None
    max_retries: int | None = None
    structured_output_mode: Literal["json_object", "json_schema"] | None = None
    unbounded_read: bool = False

    def resolve_model(self, logical_model: str) -> str:
        """Resolve a logical model name to the selected provider's request ID."""

        if self.name not in _MODEL_NAMES:
            raise ValueError(
                "LLM model resolution failed: unsupported provider "
                f"{self.name!r}; expected 'openai', 'openrouter' or 'anthropic'."
            )
        if not isinstance(logical_model, str) or not logical_model.strip():
            raise ValueError(
                f"LLM model resolution failed for provider '{self.name}': "
                "the logical model must be a non-empty string."
            )

        requested_model = logical_model.strip()
        if self.name in {"openrouter", "anthropic"} and self.model_override is not None:
            return self.model_override

        registered_model = _MODEL_NAMES[self.name].get(requested_model)
        if registered_model is not None:
            return registered_model

        if self.name == "openrouter":
            if "/" in requested_model:
                return requested_model
            raise ValueError(
                "LLM model resolution failed for provider 'openrouter': unknown "
                f"unqualified model {requested_model!r}; use a provider-qualified "
                "slug or a registered logical model ID."
            )

        if self.name == "anthropic" and not requested_model.startswith("claude-"):
            raise ValueError(f"Expected a Claude API model ID for anthropic, received {requested_model!r}")
        if "/" in requested_model:
            raise ValueError(
                "LLM model resolution failed for provider 'openai': "
                f"provider-qualified model {requested_model!r} is not supported."
            )
        return requested_model


def selected_provider_name(env: Mapping[str, str] | None = None) -> str:
    """Return the normalized selected provider name."""

    source = os.environ if env is None else env
    raw_name = source.get("ASO_LLM_PROVIDER")
    if raw_name is None:
        return DEFAULT_PROVIDER
    normalized_name = raw_name.strip().lower()
    if normalized_name not in _MODEL_NAMES:
        raise ValueError(
            "LLM provider configuration failed: ASO_LLM_PROVIDER must be "
            f"'openai', 'openrouter' or 'anthropic', not {raw_name!r}."
        )
    return normalized_name


def provider_credential_help(env: Mapping[str, str] | None = None) -> str:
    """Return focused credential setup help for the selected provider."""

    provider_name = selected_provider_name(env)
    credential_name = _credential_variable(provider_name)
    return f"Set {credential_name} for ASO_LLM_PROVIDER={provider_name}."


def provider_credentials_available(env: Mapping[str, str] | None = None) -> bool:
    """Report whether the selected provider has a non-empty credential."""

    config = get_provider_config(env, require_credentials=False)
    return bool(config.api_key.strip())


def get_provider_config(
    env: Mapping[str, str] | None = None,
    *,
    require_credentials: bool = True,
) -> ProviderConfig:
    """Resolve provider configuration from an environment mapping."""

    source = os.environ if env is None else env
    provider_name = selected_provider_name(source)
    credential_name = _credential_variable(provider_name)
    api_key = (source.get(credential_name) or "").strip()
    if require_credentials and not api_key:
        raise RuntimeError(
            f"LLM provider configuration failed for '{provider_name}': "
            f"{provider_credential_help(source)}"
        )

    if provider_name == "openai":
        return ProviderConfig(
            name="openai",
            api_key=api_key,
            base_url=_env_value_or_default(source, "OPENAI_BASE_URL", _OPENAI_BASE_URL),
            default_headers={},
            continuation_mode="previous_response_id",
            provider_preferences={},
        )

    if provider_name == "anthropic":
        endpoint = _env_value_or_default(source, "ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        override = source.get("ANTHROPIC_MODEL", "").strip() or None
        if override and not re.fullmatch(r"claude-[A-Za-z0-9.-]+", override):
            raise ValueError("ANTHROPIC_MODEL must be a direct Claude API model ID")
        workspace_id = source.get("ANTHROPIC_WORKSPACE_ID", "").strip() if api_key else ""
        return ProviderConfig(
            name="anthropic", api_key=api_key, continuation_mode="stateless",
            base_url=endpoint,
            default_headers={"anthropic-workspace-id": workspace_id} if workspace_id else {},
            provider_preferences={}, model_override=override,
            max_output_tokens_cap=_parse_optional_integer(source, "ANTHROPIC_MAX_OUTPUT_TOKENS", minimum=1),
            request_timeout_seconds=_parse_optional_float(source, "ANTHROPIC_TIMEOUT_SECONDS", minimum_exclusive=0),
            max_retries=_parse_optional_integer(source, "ANTHROPIC_MAX_RETRIES", minimum=0),
        )

    headers: dict[str, str] = {}
    referer = (source.get("OPENROUTER_HTTP_REFERER") or "").strip()
    if referer:
        headers["HTTP-Referer"] = referer

    app_title = _env_value_or_default(source, "OPENROUTER_APP_TITLE", "MODAL-ASO")
    headers["X-OpenRouter-Title"] = app_title

    provider_preferences: dict[str, Any] = {}
    provider_sort = _env_value_or_default(
        source,
        "OPENROUTER_PROVIDER_SORT",
        _OPENROUTER_DEFAULT_PROVIDER_SORT,
    ).lower()
    if provider_sort not in _OPENROUTER_PROVIDER_SORTS:
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            "OPENROUTER_PROVIDER_SORT must be 'balanced', 'price', "
            "'throughput', or 'latency'."
        )
    if provider_sort != "balanced":
        provider_preferences["sort"] = provider_sort

    zdr = _parse_optional_boolean(source, "OPENROUTER_ZDR")
    if zdr:
        provider_preferences["zdr"] = True

    data_collection = (source.get("OPENROUTER_DATA_COLLECTION") or "").strip().lower()
    if data_collection:
        if data_collection not in {"allow", "deny"}:
            raise ValueError(
                "LLM provider configuration failed for 'openrouter': "
                "OPENROUTER_DATA_COLLECTION must be 'allow' or 'deny'."
            )
        provider_preferences["data_collection"] = data_collection

    only_providers = (source.get("OPENROUTER_ONLY_PROVIDERS") or "").strip()
    if only_providers:
        provider_slugs = [slug.strip() for slug in only_providers.split(",") if slug.strip()]
        if not provider_slugs:
            raise ValueError(
                "LLM provider configuration failed for 'openrouter': "
                "OPENROUTER_ONLY_PROVIDERS must contain at least one provider slug."
            )
        provider_preferences["only"] = provider_slugs

    provider_order = (source.get("OPENROUTER_PROVIDER_ORDER") or "").strip()
    if provider_order:
        ordered_slugs = [
            slug.strip() for slug in provider_order.split(",") if slug.strip()
        ]
        if not ordered_slugs:
            raise ValueError(
                "LLM provider configuration failed for 'openrouter': "
                "OPENROUTER_PROVIDER_ORDER must contain at least one provider slug."
            )
        provider_preferences["order"] = ordered_slugs
        provider_preferences["allow_fallbacks"] = len(ordered_slugs) > 1

    model_override = (source.get("OPENROUTER_MODEL") or "").strip() or None
    if model_override is not None and not _OPENROUTER_MODEL_ID.fullmatch(model_override):
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            "OPENROUTER_MODEL must be an exact provider/model slug or qualified "
            "OpenRouter alias from https://openrouter.ai/models."
        )

    reasoning_effort = (
        source.get("OPENROUTER_REASONING_EFFORT") or ""
    ).strip().lower() or None
    if (
        reasoning_effort is not None
        and reasoning_effort not in _OPENROUTER_REASONING_EFFORTS
    ):
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            "OPENROUTER_REASONING_EFFORT must be 'none', 'minimal', 'low', "
            "'medium', 'high', 'xhigh', or 'max'."
        )

    max_output_tokens_cap = _parse_optional_integer(
        source,
        "OPENROUTER_MAX_OUTPUT_TOKENS",
        minimum=1,
    )
    request_timeout_seconds = _parse_optional_float(
        source,
        "OPENROUTER_TIMEOUT_SECONDS",
        minimum_exclusive=0,
    )
    max_retries = _parse_optional_integer(
        source,
        "OPENROUTER_MAX_RETRIES",
        minimum=0,
    )
    structured_output_mode = _env_value_or_default(
        source,
        "OPENROUTER_STRUCTURED_OUTPUT_MODE",
        _OPENROUTER_DEFAULT_STRUCTURED_OUTPUT_MODE,
    ).lower()
    if structured_output_mode not in _OPENROUTER_STRUCTURED_OUTPUT_MODES:
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            "OPENROUTER_STRUCTURED_OUTPUT_MODE must be 'json_object' or "
            "'json_schema'."
        )

    return ProviderConfig(
        name="openrouter",
        api_key=api_key,
        base_url=_env_value_or_default(source, "OPENROUTER_BASE_URL", _OPENROUTER_BASE_URL),
        default_headers=headers,
        continuation_mode="stateless",
        provider_preferences=provider_preferences,
        model_override=model_override,
        reasoning_effort_override=reasoning_effort,
        max_output_tokens_cap=max_output_tokens_cap,
        request_timeout_seconds=request_timeout_seconds,
        max_retries=max_retries,
        structured_output_mode=structured_output_mode,
    )


def build_hosted_web_search_tool(
    config: ProviderConfig,
    *,
    max_uses: int = 3,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Build the selected provider's hosted web-search tool definition."""

    _require_positive_integer(max_uses, "max_uses")
    if max_results is not None:
        _require_positive_integer(max_results, "max_results")

    if config.name == "anthropic":
        return {"type": "web_search_20250305", "name": "web_search", "max_uses": max_uses}
    if config.name == "openai":
        return {"type": "web_search"}
    if config.name != "openrouter":
        raise ValueError(
            "Hosted web-search tool construction failed: unsupported provider "
            f"{config.name!r}."
        )

    parameters: dict[str, int] = {"max_uses": max_uses}
    if max_results is not None:
        parameters["max_results"] = max_results
    return {"type": "openrouter:web_search", "parameters": parameters}


def prepare_responses_payload(
    payload: Mapping[str, Any],
    config: ProviderConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy and translate one Responses request for the selected provider."""

    if not isinstance(payload, Mapping):
        raise TypeError("LLM request preparation failed: payload must be a mapping.")

    prepared = dict(copy.deepcopy(payload))
    requested_model = prepared.get("model")
    if not isinstance(requested_model, str) or not requested_model.strip():
        raise ValueError(
            f"LLM request preparation failed for provider '{config.name}': "
            "payload.model must be a non-empty string."
        )

    requested_model = requested_model.strip()
    try:
        resolved_model = config.resolve_model(requested_model)
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"LLM request preparation failed for provider '{config.name}' and "
            f"logical model {requested_model!r}: {exc}"
        ) from None
    prepared["model"] = resolved_model
    if isinstance(prepared.get("max_output_tokens"), RoleOutputLimit):
        if uses_deepseek(config.name, resolved_model):
            prepared.pop("max_output_tokens")
        else:
            prepared["max_output_tokens"] = int(prepared["max_output_tokens"])
    attribution = {
        "provider": config.name,
        "requested_model": requested_model,
        "resolved_model": resolved_model,
    }

    if config.name == "anthropic":
        from .anthropic_messages import prepare_messages
        return prepare_messages(prepared, config), attribution

    text_config = prepared.get("text")
    text_format = (
        text_config.get("format")
        if isinstance(text_config, Mapping)
        and isinstance(text_config.get("format"), Mapping)
        else {}
    )
    requested_format_type = str(text_format.get("type") or "").strip().lower()
    canonical_output_schema: dict[str, Any] | None = None
    output_schema_name = str(text_format.get("name") or "response").strip()
    if requested_format_type == "json_schema":
        schema = text_format.get("schema")
        if not isinstance(schema, Mapping):
            raise TypeError(
                "LLM request preparation failed: json_schema format requires a schema mapping."
            )
        canonical_output_schema = dict(copy.deepcopy(schema))
        from aso_agents.structured_outputs import portable_strict_json_schema

        compiled_text = dict(copy.deepcopy(text_config))
        compiled_format = dict(copy.deepcopy(text_format))
        compiled_format["schema"] = portable_strict_json_schema(dict(schema))
        compiled_text["format"] = compiled_format
        prepared["text"] = compiled_text

    if config.name == "openai":
        return prepared, attribution
    if config.name != "openrouter":
        raise ValueError(
            "LLM request preparation failed: unsupported provider "
            f"{config.name!r} for logical model {requested_model!r}."
        )

    if "previous_response_id" in prepared:
        raise ValueError(
            "LLM request preparation failed for provider 'openrouter': "
            "previous_response_id is stateful and must not be sent."
        )

    if (
        requested_format_type == "json_schema"
        and config.structured_output_mode == "json_object"
    ):
        # OpenRouter serving endpoints use several incompatible hosted grammar
        # engines. Keep the canonical schema authoritative in the caller's
        # local validator while asking the provider only for valid JSON syntax.
        prepared_text = dict(prepared.get("text") or {})
        prepared_text["format"] = {"type": "json_object"}
        prepared["text"] = prepared_text
        if canonical_output_schema is None:
            raise TypeError(
                "LLM request preparation failed: canonical output schema is missing."
            )
        from aso_agents.schema_prompt import compact_audit_input, compact_schema_for_prompt

        compact_audit = (uses_deepseek(config.name, resolved_model)
                         and output_schema_name == "aso_goal_contract_audit_evidence_bound")
        if compact_audit:
            items = prepared.get("input")
            if isinstance(items, str):
                prepared["input"] = compact_audit_input(items)
            elif isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict) or item.get("role") != "user":
                        continue
                    if isinstance(item.get("content"), str):
                        item["content"] = compact_audit_input(item["content"])
                        continue
                    for part in item.get("content") or ():
                        if (isinstance(part, dict) and part.get("type") == "input_text"
                                and isinstance(part.get("text"), str)):
                            part["text"] = compact_audit_input(part["text"])

        schema_instruction = (
            "Return exactly one JSON value satisfying the following canonical JSON "
            "Schema. The schema is authoritative: use only its declared keys, put "
            "each value at its declared location, obey every enum and const, and do "
            "not add aliases or commentary.\n\n"
            f"Schema name: {output_schema_name}\n"
            + json.dumps(
                compact_schema_for_prompt(canonical_output_schema, share_choices=compact_audit),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        schema_input = {
            "role": "system",
            "content": [{"type": "input_text", "text": schema_instruction}],
        }
        request_input = prepared.get("input")
        if isinstance(request_input, list):
            insertion_index = 0
            while (
                insertion_index < len(request_input)
                and isinstance(request_input[insertion_index], Mapping)
                and request_input[insertion_index].get("role") == "system"
            ):
                insertion_index += 1
            prepared["input"] = [
                *request_input[:insertion_index],
                schema_input,
                *request_input[insertion_index:],
            ]
        elif isinstance(request_input, str):
            prepared["input"] = [
                schema_input,
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": request_input}],
                },
            ]
        else:
            raise TypeError(
                "LLM request preparation failed: structured JSON input must be a "
                "string or input-item list."
            )

    prepared.pop("store", None)
    extra_body_value = prepared.get("extra_body")
    if extra_body_value is None:
        extra_body: dict[str, Any] = {}
    elif isinstance(extra_body_value, Mapping):
        extra_body = dict(copy.deepcopy(extra_body_value))
    else:
        raise TypeError(
            "LLM request preparation failed for provider 'openrouter': "
            "extra_body must be a mapping."
        )

    if "previous_response_id" in extra_body:
        raise ValueError(
            "LLM request preparation failed for provider 'openrouter': "
            "previous_response_id is stateful and must not be sent."
        )
    extra_body.pop("store", None)

    top_level_preferences = prepared.pop("provider", None)
    existing_preferences = extra_body.get("provider")
    merged_preferences: dict[str, Any] = {}
    for preference_source in (existing_preferences, top_level_preferences):
        if preference_source is None:
            continue
        if not isinstance(preference_source, Mapping):
            raise TypeError(
                "LLM request preparation failed for provider 'openrouter': "
                "provider preferences must be a mapping."
            )
        merged_preferences.update(copy.deepcopy(dict(preference_source)))
    merged_preferences.update(copy.deepcopy(config.provider_preferences))
    if requested_format_type == "json_schema":
        # Do not route structured JSON calls to an endpoint that may silently
        # ignore the requested response-format parameter.
        merged_preferences["require_parameters"] = True
    if merged_preferences:
        extra_body["provider"] = merged_preferences
    else:
        extra_body.pop("provider", None)

    if config.reasoning_effort_override is not None:
        reasoning_value = prepared.get("reasoning")
        if reasoning_value is None:
            reasoning: dict[str, Any] = {}
        elif isinstance(reasoning_value, Mapping):
            reasoning = dict(copy.deepcopy(reasoning_value))
        else:
            raise TypeError(
                "LLM request preparation failed for provider 'openrouter': "
                "reasoning must be a mapping."
            )
        reasoning["effort"] = config.reasoning_effort_override
        # OpenRouter documents ``none`` as disabling reasoning. Make that
        # inferred state explicit so hybrid-thinking endpoints cannot fall
        # back to a model-level default of enabled.
        if config.reasoning_effort_override == "none":
            reasoning["enabled"] = False
        else:
            reasoning.pop("enabled", None)
        prepared["reasoning"] = reasoning

    if config.max_output_tokens_cap is not None:
        requested_limit = prepared.get("max_output_tokens")
        if requested_limit is None:
            prepared["max_output_tokens"] = config.max_output_tokens_cap
        elif (
            isinstance(requested_limit, bool)
            or not isinstance(requested_limit, int)
            or requested_limit < 1
        ):
            raise TypeError(
                "LLM request preparation failed for provider 'openrouter': "
                "max_output_tokens must be a positive integer."
            )
        else:
            prepared["max_output_tokens"] = min(
                requested_limit,
                config.max_output_tokens_cap,
            )

    if extra_body:
        prepared["extra_body"] = extra_body
    else:
        prepared.pop("extra_body", None)

    return prepared, attribution


def create_response(
    payload: Mapping[str, Any],
    config: ProviderConfig | None = None,
) -> dict[str, Any]:
    """Send a model request, resuming a bounded hosted-tool pause when necessary."""
    resolved = get_provider_config() if config is None else config
    for continuation in range(4):
        if continuation:
            before_model_request()
        data = _create_response_once(payload, resolved)
        if resolved.name != "anthropic" or data.get("stop_reason") != "pause_turn":
            return data
        if continuation == 3:
            interrupt("pause_turn", "Claude paused before completing this turn.")
        inputs = payload["input"]
        if isinstance(inputs, str):
            inputs = [{"role": "user", "content": inputs}]
        payload = {**payload, "input": [*inputs, data.replay_item]}
    raise AssertionError("unreachable")


def _create_response_once(payload: Mapping[str, Any], config: ProviderConfig) -> dict[str, Any]:
    prepared, attribution = prepare_responses_payload(payload, config)
    model = attribution["resolved_model"]
    managed = uses_deepseek(config.name, model) or config.name == "anthropic"
    # Keep independently configured accounts, models, routes and cost plans apart.
    lane = nullcontext()
    if managed and config.max_retries is None and "ASO_LLM_TRANSPORT_RETRIES" not in os.environ:
        routing = (prepared.get("extra_body") or {}).get("provider")
        key = (_client_cache_key(config), model, json.dumps(routing, sort_keys=True),
               os.environ.get("ASO_EVAL_BUDGET_FILE"), os.environ.get("ASO_LLM_CALL_RESOURCE"))
        lane = concurrent_turn(key)
    with lane as peers:
        return _dispatch_prepared_response(payload, config, prepared, attribution, peers)


def _dispatch_prepared_response(payload, resolved_config, prepared, attribution, peers):

    from aso_agents.telemetry import (
        begin_llm_call,
        complete_llm_call,
        fail_llm_call,
        instrument_openrouter_request,
    )

    deepseek = uses_deepseek(resolved_config.name, prepared["model"])
    claude = resolved_config.name == "anthropic"
    idle = idle_timeout()
    if idle is not None:
        # Respect a stricter operator timeout. Never retry a stalled, possibly
        # billable review automatically. Other workloads keep their own policy.
        idle = min(resolved_config.request_timeout_seconds or idle, idle)
        resolved_config = replace(resolved_config, request_timeout_seconds=idle)
    recover = deepseek or claude
    provider_label = "Claude" if claude else "DeepSeek"
    default_retries = provider_retry_count(resolved_config.max_retries) if recover else 0
    retry_policy = (
        TransportRetryPolicy.from_env(default_retries=default_retries)
        if resolved_config.name in {"openrouter", "anthropic"}
        else TransportRetryPolicy()
    )
    automatic_reservation_retry = (resolved_config.name == "openrouter" and resolved_config.max_retries != 0
                                   and "ASO_LLM_TRANSPORT_RETRIES" not in os.environ)
    if retry_policy.retries or recover or idle is not None:
        # Own retries here so waits release admission slots and publish a
        # provider-wide cooldown instead of multiplying hidden SDK retries.
        resolved_config = replace(resolved_config, max_retries=0, unbounded_read=deepseek)
    stream_constraints = root_array_constraints(payload)

    if not resolved_config.api_key.strip():
        raise RuntimeError(
            "LLM client configuration failed for provider "
            f"'{attribution['provider']}', logical model "
            f"{attribution['requested_model']!r}, resolved model "
            f"{attribution['resolved_model']!r}. {provider_credential_help({'ASO_LLM_PROVIDER': resolved_config.name})}"
        )

    try:
        client = _get_client(resolved_config)
    except Exception as exc:
        pending_call = begin_llm_call(attribution)
        fail_llm_call(
            pending_call,
            status="client_configuration_error",
            error_type=type(exc).__name__,
        )
        raise RuntimeError(
            "LLM client configuration failed for provider "
            f"'{attribution['provider']}', logical model "
            f"{attribution['requested_model']!r}, resolved model "
            f"{attribution['resolved_model']!r} ({type(exc).__name__})."
        ) from None

    resource_name = str(os.environ.get("ASO_LLM_CALL_RESOURCE") or "").strip()
    # An implicit retry policy must not serialize healthy jobs on a new
    # single-slot route. New calls must still honor a pause published by another worker.
    retry_only = recover and not resource_name and "ASO_LLM_TRANSPORT_RETRIES" not in os.environ
    if retry_policy.retries and not resource_name:
        route = resolved_config.provider_preferences.get("only") or [resolved_config.name]
        resource_name = scoped_resource_name("llm_transport", "_".join(route))
    # A legitimate first generation may outlast the retry window. Start that
    # window only when the first retryable failure has actually arrived.
    retry_started: float | None = None
    reservation_resource = None
    if resolved_config.name == "openrouter" and (automatic_reservation_retry or retry_policy.retries):
        key_digest = hashlib.sha256(resolved_config.api_key.encode()).hexdigest()[:16]
        reservation_resource = scoped_resource_name("openrouter_reservations", key_digest)
    retrying_reservation = False
    adjusted_context = compact_retry = False
    retry_wait = 0.0
    ordinary_retries = max(retry_policy.retries, int(automatic_reservation_retry))
    rate_rejections = capacity_rejections = 0
    # Only the conditional recovery below may reach the last iteration.
    for attempt in range(ordinary_retries + 1 + int(peers is not None)):
        # The runner counts the initial request. Check retries before joining
        # a queue and again when admitted, as another worker may use the last slot.
        if attempt:
            check_wave(1)
        # A route may have narrowed after a provider fault. Use cached endpoint
        # metadata for the remaining routes and retain any stricter user cap.
        context = set_output_allowance(client, prepared) if deepseek else None
        # Only requests affected by a provider reservation queue for its release.
        waiting = reservation_resource and (
            retrying_reservation or resource_cooldown_seconds(reservation_resource) > 0
        )
        options = {"check_wait": check_wait} if idle is not None else {}
        reservation = acquire_resource(reservation_resource, **options) if waiting else nullcontext()
        admit_route = (
            resource_name and (not waiting or resource_name != reservation_resource)
            and (not retry_only or retry_started is not None or resource_cooldown_seconds(resource_name) > 0)
        )
        admission = acquire_resource(resource_name, **options) if admit_route else nullcontext()
        with ExitStack() as permits:
            permits.enter_context(reservation)
            permits.enter_context(admission)
            if attempt:
                before_model_request()
            else:
                check_wait()
            hold = permits.enter_context(generation_budget(resolved_config.name, attribution["resolved_model"]))
            pending_call = begin_llm_call(attribution)
            call_prepared = copy.deepcopy(prepared)
            instrument_openrouter_request(call_prepared, pending_call)
            try:
                if resolved_config.name == "anthropic":
                    from .anthropic_messages import send_messages
                    response = send_messages(
                        client, call_prepared, stream_constraints, report_model_limit=True,
                        on_dispatch_limit=pending_call.record_dispatch_limit if pending_call else None,
                    )
                elif stream_constraints:
                    call_prepared["stream"] = True
                    response = consume_guarded_response(
                        client.responses.create(**call_prepared), stream_constraints,
                    )
                else:
                    response = client.responses.create(**call_prepared)
            except Exception as exc:
                details = transport_error_details(exc)
                if hold is not None and recover:
                    refusal = capacity_refusal_id(exc, resolved_config, call_prepared, details)
                    if refusal and hold.record_capacity_refusal(details["status_code"], refusal):
                        details["reservation"] = "capacity_refused"
                reason = details.get("provider_reason")
                if idle is not None and (isinstance(exc, TimeoutError) or
                                         type(exc).__name__ in {"APITimeoutError", "ReadTimeout"}):
                    fail_llm_call(
                        pending_call, status="interrupted", error_type=type(exc).__name__,
                        transport_details={**details, "attempt": attempt + 1, "will_retry": False},
                    )
                    check_wait()
                    interrupt("transport", f"Review request timed out (idle limit {idle:g} seconds). "
                              "The review remains pending.")
                if (deepseek and not adjusted_context and attempt < retry_policy.retries
                        and details.get("headers", {}).get("x-should-retry") != "false"
                        and fit_context(prepared, details, context)):
                    adjusted_context = True
                    fail_llm_call(pending_call, status="context_retry", error_type=reason,
                                  transport_details={**details, "attempt": attempt + 1, "will_retry": True})
                    continue
                hint = reservation_retry_delay(details) if reservation_resource else None
                retries = max(retry_policy.retries, int(hint is not None and automatic_reservation_retry))
                delay = retry_policy.delay(attempt, details) if retries else 0.0
                eligible = hint is not None or retryable_transport_error(exc, details)
                # Messages can send an error after opening a successful HTTP
                # stream. In that case the SDK reports the original status.
                claude_stream_error = claude and details.get("status_code") == 200
                if (claude and details.get("headers", {}).get("x-should-retry") != "false"
                        and (details.get("status_code") == 529 or reason == "overloaded_error"
                             or (claude_stream_error and reason in {"api_error", "rate_limit_error"}))):
                    eligible = True
                # Mid-stream SDK errors can carry a canonical provider code
                # without an HTTP status. Respect an explicit no-retry header.
                if (deepseek and reason in TRANSIENT_CODES and "status_code" not in details
                        and details.get("headers", {}).get("x-should-retry") != "false"):
                    eligible = True
                # A 402 can carry both payment_required and an explicit temporary
                # in-flight reservation. Only the latter with Retry-After can wait.
                if deepseek and reason in REJECTION_CODES | LENGTH_CODES and hint is None:
                    eligible = False
                interruption = transport_interruption(details, eligible) if recover else None
                if claude_stream_error and not interruption:
                    interruption = "provider_rejection"
                if eligible and retry_started is None:
                    retry_started = time.monotonic()
                will_retry = (
                    eligible and retry_started is not None and attempt < retries
                    and (retry_wait if recover else time.monotonic() - retry_started) + delay <= retry_policy.budget_seconds
                )
                if hint is not None and retries:
                    retrying_reservation = True
                    if delay <= retry_policy.budget_seconds:
                        defer_resource(reservation_resource, delay)
                elif retry_policy.retries and eligible and (
                    will_retry or not retry_only
                    or retry_policy.final_provider_pause(delay, details.get("status_code"), reason)
                ):
                    defer_resource(resource_name, delay)
                # Require a series of HTTP rate or overload rejections. Never
                # extend a partial stream, mixed failure or answered turn here.
                if (eligible and details.get("status_code") in {429, 529}
                        and reason not in REJECTION_CODES | LENGTH_CODES
                        and details.get("headers", {}).get("x-should-retry") != "false"):
                    rate_rejections += 1
                    capacity_rejections += int(capacity_rejection(resolved_config.name, details))
                if (peers is not None and not will_retry and attempt == ordinary_retries
                        and rate_rejections == attempt + 1):
                    # The cooldown is already published. Free every admission
                    # slot while waiting. An unknown bill stays reserved.
                    permits.close()
                    mode = peers.recovery(delay, remaining_wait(retry_policy.budget_seconds - retry_wait),
                                          capacity_only=capacity_rejections == rate_rejections)
                    if mode:
                        details["recovery"] = mode
                        will_retry = True
                details.update({
                    "attempt": attempt + 1, "will_retry": will_retry,
                    "cooldown_seconds": round(delay, 3) if eligible else 0.0,
                })
                if will_retry and hint is None and not claude and not details.get("recovery"):
                    details["excluded_providers_for_retry"] = avoid_failed_provider(prepared, details)
                fail_llm_call(
                    pending_call,
                    status="transport_retry" if will_retry else "interrupted" if interruption else "transport_error",
                    error_type=type(exc).__name__,
                    transport_details=details,
                )
                if will_retry:
                    retry_wait += delay
                    continue
                hint = openrouter_credit_error_hint(details) if resolved_config.name == "openrouter" else ""
                # A generic rejection or an in-flight reservation is specific
                # to this call. Only an identified account block stops a suite.
                pause_batch = (resolved_config.name == "openrouter" and details.get("status_code") == 402
                               and (details.get("provider_error") or {}).get("limit_source")
                               in {"openrouter_key_limit", "openrouter_credits"})
                if claude and (diagnostic := anthropic_request_diagnostic(exc)):
                    category, hint = diagnostic
                    pause_batch = category == "Billing"
                if interruption:
                    code = details.get("status_code")
                    prefix = f"HTTP {code}. " if code else ""
                    interrupt(interruption, prefix + (hint or f"{provider_label} request interrupted ({interruption})."),
                              pause_batch=pause_batch)
                raise RuntimeError(
                    "LLM API transport failed for provider "
                    f"'{attribution['provider']}', logical model "
                    f"{attribution['requested_model']!r}, resolved model "
                    f"{attribution['resolved_model']!r} ({type(exc).__name__}; "
                    f"HTTP {details.get('status_code', 'unknown')})."
                    + (f" {hint}" if hint else "")
                ) from None

            try:
                if isinstance(response, Mapping):
                    response_data = dict(copy.deepcopy(response))
                else:
                    model_dump = getattr(response, "model_dump", None)
                    if not callable(model_dump):
                        raise TypeError("SDK response does not provide model_dump().")
                    if resolved_config.name == "openrouter":
                        dumped_response = model_dump(exclude_none=True)
                    else:
                        dumped_response = model_dump()
                    if not isinstance(dumped_response, Mapping):
                        raise TypeError("SDK response model_dump() did not return a mapping.")
                    response_data = dict(copy.deepcopy(dumped_response))
            except Exception as exc:
                fail_llm_call(
                    pending_call,
                    status="response_parsing_error",
                    error_type=type(exc).__name__,
                )
                raise RuntimeError(
                    "LLM response parsing failed for provider "
                    f"'{attribution['provider']}', logical model "
                    f"{attribution['requested_model']!r}, resolved model "
                    f"{attribution['resolved_model']!r} ({type(exc).__name__})."
                ) from None

            if (deepseek and not response_data.get("status") and response_data.get("error")
                    and not response_data.get("output") and not response_data.get("response")):
                # An error-only envelope is a failure even if the gateway omitted
                # status. Keep its canonical error type for the retry decision.
                response_data["status"] = "failed"
            if unconfirmed_response(response_data):
                # A snapshot may already show usage and complete tool calls.
                # Keep the full reservation until the final cost is known.
                fail_llm_call(pending_call, status="interrupted", error_type="incomplete_response",
                              response=response_data)
                if recover:
                    interrupt("incomplete_response", f"{provider_label} returned an unfinished response.")
                return {"status": "incomplete", "output": [], "id": response_data.get("id"),
                        "incomplete_details": {"reason": "unfinished_response"}}
            if hold is not None:
                hold.settle(response_data)
            # Responses can report a provider failure inside an HTTP 200
            # envelope. It must follow the same bounded recovery path as a
            # retryable HTTP exception, retaining usage from every attempt.
            raw_error = response_data.get("error")
            error_code = (
                str(raw_error.get("code") or "").strip()
                if isinstance(raw_error, Mapping) else ""
            )
            response_status = str(response_data.get("status") or "").strip().lower()
            diagnostics = provider_diagnostics(response_data) if deepseek else {}
            reason = diagnostics.get("provider_reason", error_code)
            if (deepseek and response_status == "failed"
                    and reason not in LENGTH_CODES | REJECTION_CODES | TRANSIENT_CODES
                    and reason not in {"refusal", "content_filter", "content_policy_violation",
                                       "safety", "moderation_blocked", "invalid_structured_output"}):
                reason = "provider_error"
            incomplete = response_data.get("incomplete_details")
            unfinished = incomplete.get("reason") if isinstance(incomplete, Mapping) else None
            length_stop = response_status == "incomplete" and unfinished in {
                "max_output_tokens", "model_context_window_exceeded", "max_tokens", "length",
            }
            rejected = response_status == "failed" and reason in LENGTH_CODES | REJECTION_CODES | {"provider_error"}
            if (recover and length_stop) or (deepseek and rejected):
                if length_stop:
                    reason = ("context_length_exceeded" if unfinished == "model_context_window_exceeded"
                              else "max_output_tokens")
                retry = False
                if attempt < retry_policy.retries:
                    if deepseek and not adjusted_context and fit_context(prepared, diagnostics, context):
                        adjusted_context = retry = True
                    elif length_stop and not compact_retry and request_compact_completion(prepared):
                        compact_retry = retry = True
                fail_llm_call(
                    pending_call, status="length_retry" if retry else "interrupted",
                    error_type=reason, response=response_data,
                    transport_details={**diagnostics, "attempt": attempt + 1, "will_retry": retry,
                                       "response_status": response_status},
                )
                if retry:
                    continue
                interrupt(reason, f"{provider_label} did not return a complete response ({reason}).")
            transient = (reason in TRANSIENT_CODES if deepseek
                         else error_code in {"server_error", "rate_limit_exceeded"})
            if (retry_policy.retries or deepseek) and response_status == "failed" and transient:
                if retry_started is None:
                    retry_started = time.monotonic()
                details = {"response_status": "failed", "error_code": error_code, **diagnostics}
                delay = retry_policy.delay(attempt, details)
                will_retry = (
                    attempt < retry_policy.retries
                    and (retry_wait if recover else time.monotonic() - retry_started) + delay <= retry_policy.budget_seconds
                )
                if resource_name and retry_policy.retries and (
                    will_retry or not retry_only or retry_policy.final_provider_pause(delay, None, reason)
                ):
                    defer_resource(resource_name, delay)
                details.update({
                    "attempt": attempt + 1, "will_retry": will_retry,
                    "cooldown_seconds": round(delay, 3),
                })
                if will_retry:
                    details["excluded_providers_for_retry"] = avoid_failed_provider(
                        prepared, {"openrouter_metadata": response_data.get("openrouter_metadata")},
                    )
                fail_llm_call(
                    pending_call,
                    status="transport_retry" if will_retry else "interrupted" if deepseek else "transport_error",
                    error_type=error_code, transport_details=details,
                    response=response_data,
                )
                if will_retry:
                    retry_wait += delay
                    continue
                if deepseek:
                    interrupt(reason, f"{provider_label} request interrupted ({reason}).")
                raise RuntimeError(
                    "LLM API response transport failed for provider "
                    f"'{attribution['provider']}', resolved model "
                    f"{attribution['resolved_model']!r} ({error_code})."
                ) from None

            if (recover and response_status == "incomplete"
                    and unfinished not in ("invalid_structured_output", "content_filter", "pause_turn")):
                fail_llm_call(pending_call, status="interrupted", error_type="incomplete_response",
                              response=response_data, transport_details={"response_status": response_status})
                interrupt("incomplete_response", f"{provider_label} returned an incomplete response.")
            complete_llm_call(pending_call, response_data)
            if response_status == "failed":
                raw_error = response_data.get("error")
                if isinstance(raw_error, Mapping):
                    error_code = str(raw_error.get("code") or "").strip()
                    error_type = str(raw_error.get("type") or "").strip()
                    error_message = str(raw_error.get("message") or "").strip()
                    error_parts = [
                        part
                        for part in (
                            f"code={error_code}" if error_code else "",
                            f"type={error_type}" if error_type else "",
                            error_message,
                        )
                        if part
                    ]
                else:
                    error_parts = [str(raw_error).strip()] if str(raw_error or "").strip() else []
                failure_detail = "; ".join(error_parts) or "provider returned status=failed"
                exception = RuntimeError
                if (not deepseek and resolved_config.name == "openrouter" and error_code == "server_error"
                        and "ASO_LLM_TRANSPORT_RETRIES" not in os.environ):
                    exception = TransientGenerationError
                message = (
                    "LLM API response failed for provider "
                    f"'{attribution['provider']}', logical model "
                    f"{attribution['requested_model']!r}, resolved model "
                    f"{attribution['resolved_model']!r}: {failure_detail}."
                )
                if resolved_config.name == "anthropic" and error_code == "refusal":
                    raise ProviderRefusalError(message, response_data)
                raise exception(message)
            if resolved_config.name == "anthropic" and hasattr(response, "replay_item"):
                return response
            return response_data


def reset_provider_runtime_for_tests() -> None:
    """Clear cached SDK clients so tests cannot retain runtime configuration."""

    from .anthropic_messages import _model_output_limit
    with _CLIENT_CACHE_LOCK:
        _CLIENT_CACHE.clear()
        endpoint_limits.cache_clear()
        _model_output_limit.cache_clear()


def _credential_variable(provider_name: str) -> str:
    if provider_name == "anthropic":
        return "ANTHROPIC_API_KEY"
    if provider_name == "openai":
        return "OPENAI_API_KEY"
    if provider_name == "openrouter":
        return "OPENROUTER_API_KEY"
    raise ValueError(f"Unsupported LLM provider {provider_name!r}.")


def _env_value_or_default(source: Mapping[str, str], name: str, default: str) -> str:
    value = source.get(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _parse_optional_boolean(source: Mapping[str, str], name: str) -> bool | None:
    raw_value = source.get(name)
    if raw_value is None or not raw_value.strip():
        return None
    normalized_value = raw_value.strip().lower()
    if normalized_value in _TRUE_VALUES:
        return True
    if normalized_value in _FALSE_VALUES:
        return False
    raise ValueError(
        "LLM provider configuration failed for 'openrouter': "
        f"{name} must be one of 1, true, yes, on, 0, false, no, or off."
    )


def _parse_optional_integer(
    source: Mapping[str, str],
    name: str,
    *,
    minimum: int,
) -> int | None:
    raw_value = source.get(name)
    if raw_value is None or not raw_value.strip():
        return None
    try:
        value = int(raw_value.strip())
    except ValueError:
        value = minimum - 1
    if value < minimum:
        qualifier = "a positive integer" if minimum == 1 else "a non-negative integer"
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            f"{name} must be {qualifier}."
        )
    return value


def _parse_optional_float(
    source: Mapping[str, str],
    name: str,
    *,
    minimum_exclusive: float,
) -> float | None:
    raw_value = source.get(name)
    if raw_value is None or not raw_value.strip():
        return None
    try:
        value = float(raw_value.strip())
    except ValueError:
        value = minimum_exclusive
    if not math.isfinite(value) or value <= minimum_exclusive:
        raise ValueError(
            "LLM provider configuration failed for 'openrouter': "
            f"{name} must be a positive number."
        )
    return value


def _require_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _client_cache_key(config: ProviderConfig) -> _ClientCacheKey:
    return (
        config.name,
        config.base_url,
        tuple(sorted(config.default_headers.items())),
        config.request_timeout_seconds,
        config.max_retries,
        config.unbounded_read,
        idle_timeout() is not None,
        hmac.digest(
            _CREDENTIAL_FINGERPRINT_KEY,
            config.api_key.encode("utf-8"),
            "sha256",
        ),
    )


def _get_client(config: ProviderConfig) -> Any:
    if not config.api_key.strip():
        raise RuntimeError(
            f"LLM provider configuration failed for '{config.name}': "
            f"{provider_credential_help({'ASO_LLM_PROVIDER': config.name})}"
        )

    cache_key = _client_cache_key(config)
    with _CLIENT_CACHE_LOCK:
        cached_client = _CLIENT_CACHE.get(cache_key)
        if cached_client is not None:
            return cached_client

        client_kwargs: dict[str, Any] = {
            "api_key": config.api_key,
            "base_url": config.base_url,
        }
        if config.name == "openrouter":
            client_kwargs["max_retries"] = (
                _OPENROUTER_MAX_RETRIES
                if config.max_retries is None
                else config.max_retries
            )
            if config.request_timeout_seconds is not None and config.unbounded_read and idle_timeout() is not None:
                seconds = config.request_timeout_seconds
                client_kwargs["timeout"] = Timeout(seconds, connect=min(35.0, seconds),
                                                   write=min(120.0, seconds), pool=min(35.0, seconds))
            elif config.request_timeout_seconds is not None:
                client_kwargs["timeout"] = config.request_timeout_seconds
            elif config.unbounded_read:
                client_kwargs["timeout"] = Timeout(None, connect=35.0, write=120.0, pool=35.0)
        if config.default_headers:
            client_kwargs["default_headers"] = dict(config.default_headers)
        if idle_timeout() is not None and config.request_timeout_seconds is not None:
            from .provider_read import guarded_client
            client_kwargs["http_client"] = guarded_client(
                config.name, client_kwargs.get("timeout", config.request_timeout_seconds))
        if config.name == "anthropic":
            from anthropic import Anthropic
            if config.max_retries is not None:
                client_kwargs["max_retries"] = config.max_retries
            if config.request_timeout_seconds is not None:
                client_kwargs["timeout"] = config.request_timeout_seconds
            client = Anthropic(**client_kwargs)
        else:
            if config.name == "openai" and config.request_timeout_seconds is not None:
                client_kwargs["timeout"] = config.request_timeout_seconds
                if config.max_retries is not None:
                    client_kwargs["max_retries"] = config.max_retries
            client = OpenAI(**client_kwargs)
        _CLIENT_CACHE[cache_key] = client
        return client


__all__ = [
    "ProviderConfig",
    "build_hosted_web_search_tool",
    "create_response",
    "get_provider_config",
    "prepare_responses_payload",
    "provider_credential_help",
    "provider_credentials_available",
    "reset_provider_runtime_for_tests",
    "selected_provider_name",
]
