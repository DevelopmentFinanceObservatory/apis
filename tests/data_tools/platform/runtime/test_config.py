"""dfo_data_tools.platform.runtime.config: the platform-wide CORS allowlist parser, the
shared executor's default capacity, and the message a settings load fails with.
"""

from __future__ import annotations

import pydantic
import pytest
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.platform.runtime.config import (
    PublicSiteSettings,
    env_validation_error_message,
    executor_max_workers,
    parse_cors_origins,
)


class TestParseCorsOrigins:
    def test_no_env_set_returns_empty(self, monkeypatch):
        monkeypatch.delenv("DFO_CORS_ORIGINS", raising=False)
        assert parse_cors_origins() == []

    def test_dfo_cors_origins_parsed_and_stripped(self, monkeypatch):
        monkeypatch.setenv("DFO_CORS_ORIGINS", " https://a.example.com , https://b.example.com ")
        assert parse_cors_origins() == ["https://a.example.com", "https://b.example.com"]

    def test_explicit_empty_dfo_cors_origins_returns_empty(self, monkeypatch):
        monkeypatch.setenv("DFO_CORS_ORIGINS", "")
        assert parse_cors_origins() == []


class TestExecutorMaxWorkers:
    def test_default_is_32(self, monkeypatch):
        monkeypatch.delenv("DFO_EXECUTOR_MAX_WORKERS", raising=False)
        assert executor_max_workers() == 32

    def test_reads_env_at_call_time(self, monkeypatch):
        monkeypatch.setenv("DFO_EXECUTOR_MAX_WORKERS", "4")
        assert executor_max_workers() == 4

    def test_raises_on_non_positive(self, monkeypatch):
        monkeypatch.setenv("DFO_EXECUTOR_MAX_WORKERS", "0")
        with pytest.raises(pydantic.ValidationError, match="greater than or equal to 1"):
            executor_max_workers()


class _Window(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WINDOW_")

    low: int = 0
    high: int = 1

    @model_validator(mode="after")
    def _ordered(self) -> _Window:
        if self.high <= self.low:
            raise ValueError(f"WINDOW_HIGH must be > WINDOW_LOW ({self.low}), got {self.high}")
        return self


@pytest.mark.parametrize(
    ("env", "message"),
    [
        pytest.param(
            {"WINDOW_LOW": "x"},
            "invalid env var WINDOW_LOW: Input should be a valid integer, unable to parse "
            "string as an integer",
            id="a-field-names-its-variable",
        ),
        pytest.param(
            {"WINDOW_LOW": "5", "WINDOW_HIGH": "2"},
            "WINDOW_HIGH must be > WINDOW_LOW (5), got 2",
            id="a-model-validator-gives-its-own-message",
        ),
    ],
)
def test_env_validation_error_message(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], message: str
) -> None:
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    with pytest.raises(pydantic.ValidationError) as raised:
        _Window()

    assert env_validation_error_message(raised.value, env_prefix="WINDOW_") == message


@pytest.mark.parametrize(
    "url",
    [
        "ftp://site.example",
        "https://site.example/path",
        "site.example",
        "https://user:secret@site.example",
        "https://user@site.example",
        "https://site.example:bad",
        "https://site.example:99999",
    ],
)
def test_the_public_site_url_must_be_an_http_origin(url):
    with pytest.raises(ValueError, match="origin"):
        PublicSiteSettings(public_site_url=url)


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://site.example:8443", "https://site.example:8443"),
        ("http://[::1]:8080/", "http://[::1]:8080"),
    ],
)
def test_the_public_site_url_keeps_a_port_and_brackets_an_ipv6_host(url, origin):
    assert PublicSiteSettings(public_site_url=url).public_site_url == origin


def test_the_public_site_url_drops_a_trailing_slash():
    assert PublicSiteSettings(public_site_url="https://site.example/").public_site_url == (
        "https://site.example"
    )
