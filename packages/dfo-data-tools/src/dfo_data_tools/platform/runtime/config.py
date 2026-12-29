"""Platform-wide environment settings: CORS, shared executor capacity, the public website and
caller resolution."""

from __future__ import annotations

from functools import cache
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def env_validation_errors(
    exc: ValidationError, *, env_prefix: str, settings: type[BaseSettings] | None = None
) -> list[tuple[str, str]]:
    """Each validation error as its environment variable and Pydantic's reason.

    A field with a string `validation_alias` of `settings` is read from the variable the alias
    names, with no prefix, so that name is returned as is. Any other field is read from
    `env_prefix` and its upper-cased name. An error of the whole model, a model validator's,
    names no variable: it is returned with an empty name and the validator's message, which
    names the variables it compares."""
    aliases = {
        field.validation_alias
        for field in (settings.model_fields.values() if settings is not None else ())
        if isinstance(field.validation_alias, str)
    }
    errors: list[tuple[str, str]] = []
    for error in exc.errors():
        if not error["loc"]:
            raised = error.get("ctx", {}).get("error")
            errors.append(("", str(raised) if raised is not None else error["msg"]))
            continue
        name = ".".join(str(part) for part in error["loc"])
        variable = name if name in aliases else f"{env_prefix}{name.upper()}"
        errors.append((variable, error["msg"]))
    return errors


def env_validation_error_message(
    exc: ValidationError, *, env_prefix: str, settings: type[BaseSettings] | None = None
) -> str:
    """Format each validation error with its environment variable and Pydantic's reason
    (`env_validation_errors`), and a model validator's error as its message."""
    return "; ".join(
        f"invalid env var {variable}: {reason}" if variable else reason
        for variable, reason in env_validation_errors(exc, env_prefix=env_prefix, settings=settings)
    )


class _PlatformSettings(BaseSettings):
    """Read settings when `parse_cors_origins` or `executor_max_workers` runs. The
    platform factory imports this module before `dfo_apis.search.runtime.config` loads
    the repository root's `.env`. Reading at import would miss those values.
    """

    model_config = SettingsConfigDict(env_prefix="DFO_")

    request_metrics: bool = False
    cors_origins: str = ""
    executor_max_workers: int = Field(default=32, ge=1)


def request_metrics_enabled() -> bool:
    return _PlatformSettings().request_metrics


def parse_cors_origins() -> list[str]:
    """Parse comma-separated `DFO_CORS_ORIGINS`. An empty value does not add any CORS headers.

    Read at app creation time so environment changes after import are honoured."""
    raw = _PlatformSettings().cors_origins
    return [o.strip() for o in raw.split(",") if o.strip()]


def executor_max_workers() -> int:
    """Shared executor capacity (see dfo_data_tools.platform.runtime.executor / dfo_data_tools.platform.web.app)."""
    return _PlatformSettings().executor_max_workers


class RouteEmissionSettings(BaseSettings):
    """Whether links name the `/v2` routes. Turned off, they name `/api` routes, which the
    service does not serve."""

    model_config = SettingsConfigDict(env_prefix="DFO_")

    emit_v2_paths: bool = True


@cache
def emits_v2_paths() -> bool:
    """Whether `DFO_EMIT_V2_PATHS` is on, read once: the setting is fixed for the lifetime of a
    service process. A test that changes it calls `emits_v2_paths.cache_clear()`."""
    return RouteEmissionSettings().emit_v2_paths


class PublicSiteSettings(RouteEmissionSettings):
    """The public website both surfaces link to from download bundles.

    `public_site_url` (`DFO_PUBLIC_SITE_URL`, required) is the website origin, which also
    proxies `/api/*`. Bundles print every link under it. `site_dataset_links`
    (`DFO_SITE_DATASET_LINKS`, default false) adds the website's `/data?spec=&v=` page to
    bundles of a standalone definition with a described identity, once the website serves
    that route. `DFO_EMIT_V2_PATHS` (default true) selects the v2 links. A pinned definition (`kind: "stat_var"`) gets none, because the website
    replays the identity through Search, which refuses the pinned arm.
    """

    model_config = SettingsConfigDict(env_prefix="DFO_")

    public_site_url: str = Field(min_length=1)
    site_dataset_links: bool = False

    @field_validator("public_site_url")
    @classmethod
    def _origin(cls, value: str) -> str:
        """An `http` or `https` origin with the trailing slash removed. User info, a path, query
        or fragment is refused, because bundles append their paths and print the origin."""
        parts = urlsplit(value.rstrip("/"))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("must be an http or https origin, such as https://example.org")
        if parts.username is not None or parts.password is not None:
            raise ValueError("must be an origin without user info")
        if parts.path or parts.query or parts.fragment:
            raise ValueError("must be an origin without a path, query or fragment")
        try:
            port = parts.port
        except ValueError:
            raise ValueError("must be an origin with a port from 0 to 65535") from None
        host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        return f"{parts.scheme}://{host}" + (f":{port}" if port is not None else "")

    @classmethod
    def from_env(cls) -> PublicSiteSettings:
        """Read the public link settings. Raises `ValueError` naming the variable at fault."""
        try:
            return cls()
        except ValidationError as exc:
            raise ValueError(env_validation_error_message(exc, env_prefix="DFO_")) from exc


class CallerSettings(BaseSettings):
    """How `dfo_data_tools.platform.wire.caller.resolve_caller` names the caller of a request.

    `caller_principal` (`DFO_CALLER_PRINCIPAL`) is the secret the website and the Studio harness
    send in `x-dfo-caller-principal` beside the caller they name in `x-dfo-caller`: the website's
    `ip:` address key or, for a request made with an API key, its `user:` account key, or the
    harness's `conversation:` key for one conversation. A request whose
    principal header does not match it, or arrives while it is empty, refuses `internal_error` (500,
    not retryable). Empty trusts no `x-dfo-caller`. `caller_hmac_key` (`DFO_CALLER_HMAC_KEY`) keys
    the caller digest of a request that reaches this service directly, and must equal the website's
    `CALLER_HMAC_KEY` so both paths name a client by one key. Empty refuses such callers wherever an
    allowance applies.
    `trusted_proxy_hops` (`DFO_TRUSTED_PROXY_HOPS`, default 0) is how many X-Forwarded-For
    entries from the right the proxies in front of this service appended after the client's,
    as the website's `TRUSTED_PROXY_HOPS` counts them.
    """

    model_config = SettingsConfigDict(env_prefix="DFO_")

    caller_principal: SecretStr = SecretStr("")
    caller_hmac_key: SecretStr = SecretStr("")
    trusted_proxy_hops: int = Field(default=0, ge=0)

    @classmethod
    def from_env(cls) -> CallerSettings:
        """Read the three variables. Raises `ValueError` naming the variable at fault."""
        try:
            return cls()
        except ValidationError as exc:
            raise ValueError(env_validation_error_message(exc, env_prefix="DFO_")) from exc
