from __future__ import annotations

import pytest
from google.genai.types import ThinkingConfig, ThinkingLevel

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients.llm import (
    LLM,
    for_stage,
)
from dfo_apis.search.runtime.clients.llm_clients import (
    STAGE_OUTPUT_TOKENS,
    STAGE_THINKING_LEVELS,
    temperature_for_model,
    thinking_config_for_model,
)
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._reading import ReadingLLM, target
from tests.fixtures import FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


class TestGemini3AndEarly31:
    def test_bare_gemini_3_temperature(self):
        assert temperature_for_model("gemini-3") == 0.0

    def test_bare_gemini_3_thinking(self):
        config = thinking_config_for_model("gemini-3")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)

    def test_gemini_3_1_flash_lite_temperature(self):
        assert temperature_for_model("gemini-3.1-flash-lite") == 0.0

    def test_gemini_3_1_flash_lite_thinking(self):
        config = thinking_config_for_model("gemini-3.1-flash-lite")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)


class TestGemini35Plus:
    def test_gemini_3_5_flash_lite_temperature(self):
        assert temperature_for_model("gemini-3.5-flash-lite") is None

    def test_gemini_3_5_flash_lite_thinking(self):
        config = thinking_config_for_model("gemini-3.5-flash-lite")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)

    def test_gemini_3_6_flash_temperature(self):
        assert temperature_for_model("gemini-3.6-flash") is None

    def test_gemini_3_6_flash_thinking(self):
        config = thinking_config_for_model("gemini-3.6-flash")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)

    def test_multi_digit_minor_gemini_3_10_treated_as_3_5_plus(self):
        """gemini-3.10 parses as minor=10 (>= 5) via the regex's multi-digit \\d+ group."""
        assert temperature_for_model("gemini-3.10-flash") is None
        config = thinking_config_for_model("gemini-3.10-flash")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)


class TestLatestAliases:
    def test_gemini_flash_latest_temperature(self):
        assert temperature_for_model("gemini-flash-latest") is None

    def test_gemini_flash_latest_thinking(self):
        config = thinking_config_for_model("gemini-flash-latest")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)

    def test_gemini_flash_lite_latest_temperature(self):
        assert temperature_for_model("gemini-flash-lite-latest") is None

    def test_gemini_flash_lite_latest_thinking(self):
        config = thinking_config_for_model("gemini-flash-lite-latest")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)


class TestGemini25Era:
    def test_gemini_2_5_temperature(self):
        assert temperature_for_model("gemini-2.5-flash") == 0.0

    def test_gemini_2_5_thinking(self):
        config = thinking_config_for_model("gemini-2.5-flash")
        assert config == ThinkingConfig(thinking_budget=0, include_thoughts=False)


class TestUnknownModels:
    def test_gemma_style_name_temperature(self):
        assert temperature_for_model("gemma-7b") == 0.0

    def test_gemma_style_name_thinking_is_none(self):
        assert thinking_config_for_model("gemma-7b") is None

    def test_unknown_gemini_name_temperature(self):
        assert temperature_for_model("gemini-future-model") == 0.0

    def test_unknown_gemini_name_thinking_defaults_to_minimal(self):
        config = thinking_config_for_model("gemini-future-model")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)


class TestThinkingLevelOverride:
    def test_gemini_3_5_plus_override_applied(self):
        config = thinking_config_for_model("gemini-3.5-flash-lite", "medium")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.MEDIUM)

    def test_latest_alias_override_applied(self):
        config = thinking_config_for_model("gemini-flash-lite-latest", "high")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.HIGH)

    def test_bare_gemini_3_override_applied(self):
        config = thinking_config_for_model("gemini-3", "low")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)

    def test_unknown_gemini_override_applied(self):
        config = thinking_config_for_model("gemini-future-model", "minimal")
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.MINIMAL)

    def test_gemma_override_not_applied(self):
        assert thinking_config_for_model("gemma-7b", "high") is None

    def test_gemini_2_5_override_not_applied(self):
        config = thinking_config_for_model("gemini-2.5-flash", "high")
        assert config == ThinkingConfig(thinking_budget=0, include_thoughts=False)

    def test_none_override_keeps_model_default(self):
        config = thinking_config_for_model("gemini-3.5-flash-lite", None)
        assert config == ThinkingConfig(thinking_level=ThinkingLevel.LOW)


class TestLLMSeedConfigVsKwarg:
    def test_kwarg_seed_overrides_config_default(self, search_settings):
        search_settings(llm_seed=7)
        assert LLM(seed=42)._seed == 42

    def test_none_kwarg_falls_back_to_config_seed(self, search_settings):
        search_settings(llm_seed=7)
        assert LLM()._seed == 7

    def test_kwarg_thinking_level_overrides_config_default(self, search_settings):
        search_settings(llm_thinking_level="low")
        assert LLM(thinking_level="high")._thinking_level == "high"

    def test_none_kwarg_falls_back_to_config_thinking_level(self, search_settings):
        search_settings(llm_thinking_level="low")
        assert LLM()._thinking_level == "low"

    def test_generate_structured_uses_effective_thinking_level(self, monkeypatch):
        llm = LLM(model="gemini-3.5-flash-lite", thinking_level="high")
        assert thinking_config_for_model(llm._model, llm._thinking_level) == ThinkingConfig(
            thinking_level=ThinkingLevel.HIGH
        )


class TestForStageIdentity:
    @pytest.mark.parametrize("stage", STAGE_OUTPUT_TOKENS)
    def test_fake_llm_returned_unchanged(self, stage):
        fake = FakeLLM()
        assert for_stage(fake, stage) is fake


class TestForStageClone:
    def test_clone_pins_level_without_mutating_original(self, monkeypatch):
        monkeypatch.setitem(STAGE_THINKING_LEVELS, "bind", "minimal")
        llm = LLM(model="gemini-2.5-flash", seed=99)

        clone = for_stage(llm, "bind")

        assert clone is not llm
        assert clone._thinking_level == "minimal"
        assert llm._thinking_level is None
        assert clone._model == "gemini-2.5-flash"
        assert clone._seed == 99

    def test_explicit_thinking_level_still_outranks_patched_stage(self, monkeypatch):
        monkeypatch.setitem(STAGE_THINKING_LEVELS, "bind", "minimal")
        llm = LLM(thinking_level="high")

        clone = for_stage(llm, "bind")
        assert (clone._thinking_level, clone._output_tokens) == ("high", 16_384)  # ty: ignore[unresolved-attribute]


class TestForStageWiring:
    def test_reading_and_bind_calls_see_configured_thinking_levels(self, search_settings):
        search_settings(llm_thinking_level=None)

        class _RecordingLLM(LLM):
            def __init__(self) -> None:
                super().__init__()
                self._fake = ReadingLLM(target(measures=["total population"], entities=["India"]))
                self.calls: list[tuple[str, str | None, int | None]] = []

            async def generate_structured(self, *, prompt, system, schema):
                self.calls.append((schema.__name__, self._thinking_level, self._output_tokens))
                return await self._fake.generate_structured(
                    prompt=prompt, system=system, schema=schema
                )

        recorder = _RecordingLLM()
        offline_resolve(make_request("total population India"), llm=recorder)
        assert recorder.calls == [
            ("Target", None, 8_192),
            ("_UniversalBindOutput", "minimal", 16_384),
        ]


class TestConfigSeedAndThinkingLevelEnvBinding:
    """Parses `SearchSettings` directly: reloading `runtime.config` leaves a second module that
    fixture patches cannot see.
    """

    def test_seed_unset_is_one(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("SEARCH_LLM_SEED", raising=False)
        assert config.SearchSettings().llm_seed == 1

    def test_seed_env_parsed_as_int(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("SEARCH_LLM_SEED", "42")
        assert config.SearchSettings().llm_seed == 42

    def test_seed_explicit_empty_string_is_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("SEARCH_LLM_SEED", "")
        assert config.SearchSettings().llm_seed is None

    def test_thinking_level_unset_is_none(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("SEARCH_LLM_THINKING_LEVEL", raising=False)
        assert config.SearchSettings().llm_thinking_level is None

    def test_thinking_level_env_accepts_each_valid_value(self, monkeypatch: pytest.MonkeyPatch):
        for value in ("minimal", "low", "medium", "high"):
            monkeypatch.setenv("SEARCH_LLM_THINKING_LEVEL", value)
            assert config.SearchSettings().llm_thinking_level == value  # must not raise

    def test_thinking_level_invalid_value_raises(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("SEARCH_LLM_THINKING_LEVEL", "extreme")
        with pytest.raises(ValueError, match="SEARCH_LLM_THINKING_LEVEL"):
            config.SearchSettings()


class TestEngineModelDefaultIsPinned:
    """A concrete model id, so a `-latest` alias cannot move an eval baseline."""

    def test_default_is_not_a_latest_alias(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("SEARCH_ENGINE_MODEL", raising=False)
        assert not config.SearchSettings().engine_model.endswith("-latest")

    def test_default_is_the_pinned_concrete_id(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("SEARCH_ENGINE_MODEL", raising=False)
        assert config.SearchSettings().engine_model == "gemini-3.5-flash-lite"
