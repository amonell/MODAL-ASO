"""Built-in model roles, resolved by the selected provider at call time."""

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_PROVIDER = "openrouter"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1017"

# Keep defaults separate from explicit model IDs so role-specific overrides
# retain their meaning. Both roles use Flash on OpenRouter; opting into OpenAI
# preserves that provider's existing standard and small model choices.
DEFAULT_MODEL = "modal-default"
DEFAULT_SMALL_MODEL = "modal-small"


class RoleOutputLimit(int):
    """A built-in role suggestion, distinguishable from an operator's explicit limit."""


def uses_deepseek(provider: str, resolved_model: str) -> bool:
    return provider == "openrouter" and resolved_model.lower().startswith("deepseek/")


def provider_retry_count(configured: int | None) -> int:
    """Retries managed by the application unless the operator sets the transport policy."""
    return 3 if configured is None else min(configured, 20)
