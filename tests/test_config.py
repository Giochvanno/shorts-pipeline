"""Config loading: the real files are valid, and every broken variant fails loudly."""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline.cli import main
from pipeline.config import (
    DEFAULT_CONFIG_DIR,
    HARD_BANNED_TOPICS,
    HARD_FORBIDDEN_VISUALS,
    ConfigError,
    list_series,
    load_channel,
    load_series,
    load_topics,
)

SERIES = "fact-of-day"

Mutator = Callable[[dict[str, Any]], None]


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """A private copy of the real config/ that a test may break."""
    return Path(shutil.copytree(DEFAULT_CONFIG_DIR, tmp_path / "config"))


def _edit(path: Path, mutate: Mutator) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def _edit_series(config_dir: Path, mutate: Mutator) -> None:
    _edit(config_dir / "series" / f"{SERIES}.yaml", mutate)


# --- the real files ---------------------------------------------------------------


def test_real_channel_config_is_valid() -> None:
    channel = load_channel()

    assert channel.mode.real_ports == ()  # in the repo nothing may spend money by default
    assert channel.models.llm.api_fallback is False  # separate money: off unless enabled
    assert channel.upload.privacy == "private"  # test phase: never public by accident
    # Limits for the frames stage, not ahead of it (a redraw loop must hit a wall).
    assert channel.budget.max_cash_per_video_usd == pytest.approx(0.90)
    assert channel.budget.max_image_cash_per_video_usd == pytest.approx(0.75)
    assert channel.budget.max_cash_monthly_usd == pytest.approx(20.0)
    images = channel.models.images
    assert images.primary.model == "google/nano-banana-2.1"
    assert images.fallback is not None and images.fallback.provider == "fal"


def test_every_real_series_is_valid() -> None:
    ids = list_series()

    assert SERIES in ids
    for series_id in ids:
        assert load_series(series_id).id == series_id


def test_hard_rules_cannot_be_removed_by_a_series(config_dir: Path) -> None:
    def drop_extras(d: dict[str, Any]) -> None:
        d["visual_bible"]["extra_forbidden"] = []
        d["script"]["extra_banned_topics"] = []

    _edit_series(config_dir, drop_extras)
    series = load_series(SERIES, config_dir)

    assert set(HARD_FORBIDDEN_VISUALS) <= set(series.visual_bible.forbidden)
    assert set(HARD_BANNED_TOPICS) <= set(series.script.banned_topics)


def test_series_extras_are_added_to_hard_rules(config_dir: Path) -> None:
    _edit_series(config_dir, lambda d: d["visual_bible"].update(extra_forbidden=["neon"]))

    assert "neon" in load_series(SERIES, config_dir).visual_bible.forbidden


def test_structures_may_say_how_to_build_them(config_dir: Path) -> None:
    structures = {"warning": "Open on the threat.", "rules": "", "file": "A report."}
    _edit_series(config_dir, _set("format", "structures", structures))

    assert load_series(SERIES, config_dir).format.structures == structures


def test_a_plain_list_of_structures_has_no_descriptions() -> None:
    structures = load_series(SERIES).format.structures

    assert list(structures) == ["question_reveal", "myth_vs_fact", "countdown", "comparison"]
    assert set(structures.values()) == {""}


def test_a_flash_is_a_light_not_a_camera_interface(config_dir: Path) -> None:
    _edit_series(config_dir, _set("visual_bible", "lighting", "harsh camera flash at night"))

    assert load_series(SERIES, config_dir).visual_bible.lighting == "harsh camera flash at night"


def test_a_series_is_about_facts_unless_it_says_fiction() -> None:
    assert load_series(SERIES).script.kind == "facts"
    assert load_series("analog-horror").script.kind == "fiction"


# --- broken variants ----------------------------------------------------------------


def _fal(d: dict[str, Any], model: str) -> dict[str, Any]:
    profile: dict[str, Any] = d["models"]["images"]["fal_models"][model]
    return profile


def _set(section: str, key: str, value: Any) -> Mutator:
    return lambda d: d[section].update({key: value})


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        pytest.param(_set("voice", "stabilty", 0.5), "stabilty", id="typo-in-key"),
        pytest.param(_set("visual_bible", "palette", ["#12345"]), "palette", id="bad-hex"),
        pytest.param(_set("format", "duration_s", {"min": 50, "max": 30}), "min", id="min-gt-max"),
        pytest.param(_set("format", "duration_s", {"min": 15, "max": 90}), "15-60", id="too-long"),
        pytest.param(_set("format", "structures", ["a", "b"]), "structures", id="few-structures"),
        pytest.param(_set("format", "structures", ["a", "a", "b"]), "unique", id="dup-structures"),
        pytest.param(
            _set("format", "structures", {"a": "", " ": "x", "b": ""}), "empty", id="blank-name"
        ),
        pytest.param(_set("script", "kind", "poetry"), "kind", id="unknown-script-kind"),
        pytest.param(
            _set("visual_bible", "style_prefix", "grainy found-footage photo"),
            "on-screen text",
            id="style-cues-camera-text",
        ),
        pytest.param(
            _set("visual_bible", "camera", "Security Camera view from above"),
            "security camera",
            id="camera-cues-camera-text",
        ),
        pytest.param(
            _set("visual_bible", "shots", {"wide": "a dashcam view of the street"}),
            "shots.wide names 'dashcam'",
            id="shot-cues-camera-text",
        ),
        pytest.param(
            _set("visual_bible", "shots", {"Wide Shot": "from far away"}),
            "shot name",
            id="bad-shot-name",
        ),
        pytest.param(
            _set("visual_bible", "shots", {"wide": "  "}), "no camera line", id="empty-shot"
        ),
        pytest.param(
            _set("visual_bible", "max_attempts_per_scene", 5), "max_attempts", id="too-many-tries"
        ),
        pytest.param(_set("voice", "stability", 1.5), "stability", id="unit-out-of-range"),
        pytest.param(_set("voice", "scene_pause_s", 5), "scene_pause_s", id="pause-too-long"),
        pytest.param(_set("voice", "end_pause_s", 4), "end_pause_s", id="hold-too-long"),
        pytest.param(
            _set("visual_bible", "max_shot_repeats", 2), "needs visual_bible.shots", id="no-shots"
        ),
        pytest.param(
            lambda d: d["visual_bible"].update(
                {"shots": {"a": "x", "b": "y"}, "max_shot_repeats": 1}
            ),
            "cannot frame",
            id="too-few-shots",
        ),
        pytest.param(
            _set("script", "variety", {"entity": ["only one"]}), "at least two", id="variety-one"
        ),
        pytest.param(
            _set("script", "variety", {"entity": ["a", "a"]}), "listed twice", id="variety-dup"
        ),
        pytest.param(
            lambda d: d.update({"package": {"hashtags": ["#two words"]}}),
            "hashtag",
            id="bad-hashtag",
        ),
        pytest.param(
            _set("format", "words_per_second", 1.0), "words_per_second", id="too-slow-to-plan"
        ),
        pytest.param(
            _set("captions", "highlight_color", "#123456"), "palette", id="caption-off-palette"
        ),
        pytest.param(_set("safe_zone", "right", 500), "right", id="zone-out-of-range"),
        pytest.param(_set("animation", "mode", "most"), "mode", id="unknown-animation-mode"),
        pytest.param(_set("safe_zone", "left", 300), "600 px for text", id="zone-no-room"),
        pytest.param(
            lambda d: d["captions"].update({"bottom_margin_ratio": 0.22}),
            "bottom_margin_ratio",
            id="old-caption-margin",  # replaced by safe_zone.bottom
        ),
    ],
)
def test_broken_series_is_rejected(config_dir: Path, mutate: Mutator, message: str) -> None:
    _edit_series(config_dir, mutate)

    with pytest.raises(ConfigError, match=message) as exc:
        load_series(SERIES, config_dir)

    assert f"{SERIES}.yaml" in str(exc.value)  # the error names the file to fix


def test_unknown_provider_is_rejected(config_dir: Path) -> None:
    def typo(d: dict[str, Any]) -> None:
        d["models"]["tts"]["primary"]["provider"] = "elevenlab"

    _edit(config_dir / "channel.yaml", typo)

    with pytest.raises(ConfigError, match="provider"):
        load_channel(config_dir)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["mode"].update(tts="real"), "switched together"),
        (lambda d: d["mode"].update(stt="real"), "switched together"),
        (lambda d: d["models"]["tts"].update(usd_per_credit=-1), "usd_per_credit"),
        (lambda d: d["models"]["tts"].update(usd_per_credit=0.2), "usd_per_credit"),
        (lambda d: d["models"]["tts"].pop("timeout_s"), "timeout_s"),
        (lambda d: _fal(d, "fal-ai/flux/dev").update(usd_per_image=0.04), "exactly one"),
        (lambda d: _fal(d, "fal-ai/flux/dev").pop("usd_per_megapixel"), "exactly one"),
        (lambda d: _fal(d, "fal-ai/flux/dev")["params"].update(seed=1), "may not set seed"),
        (lambda d: _fal(d, "fal-ai/flux/dev").update(size="9:16"), "size"),
        (
            lambda d: d["models"]["images"]["fal_models"].pop("google/nano-banana-2.1"),
            "no fal_models entry for the primary",
        ),
        (
            lambda d: d["models"]["images"]["fal_models"].pop("fal-ai/flux-2"),
            "no fal_models entry for the fallback",
        ),
    ],
    ids=[
        "real-voice-fake-check",
        "fake-voice-real-check",
        "negative-price",
        "price-typo",
        "no-timeout",
        "image-two-prices",
        "image-no-price",
        "image-param-overrides-adapter",
        "image-size-mode-typo",
        "primary-image-model-without-profile",
        "fallback-image-model-without-profile",
    ],
)
def test_broken_channel_is_rejected(config_dir: Path, mutate: Mutator, message: str) -> None:
    _edit(config_dir / "channel.yaml", mutate)

    with pytest.raises(ConfigError, match=message):
        load_channel(config_dir)


def test_series_id_must_match_file_name(config_dir: Path) -> None:
    _edit_series(config_dir, lambda d: d.update(id="other-series"))

    with pytest.raises(ConfigError, match="file name"):
        load_series(SERIES, config_dir)


def test_invalid_yaml_is_a_config_error(config_dir: Path) -> None:
    (config_dir / "channel.yaml").write_text("channel: [unclosed", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid YAML"):
        load_channel(config_dir)


def test_missing_series_is_a_config_error(config_dir: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_series("no-such-series", config_dir)


# --- CLI ----------------------------------------------------------------------------


def test_check_config_passes_on_real_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-config"]) == 0
    assert f"ok  series/{SERIES}.yaml" in capsys.readouterr().out


def test_check_config_fails_on_broken_config(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit_series(config_dir, _set("voice", "speed", 3.0))

    assert main(["check-config", "--config-dir", str(config_dir)]) == 1
    assert "speed" in capsys.readouterr().err


def test_check_config_is_honest_about_planned_settings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["check-config"]) == 0
    out = capsys.readouterr().out

    assert "planned: animation.mode" in out  # set in the series, not used by the render yet
    assert "assets/music" in out


def test_check_config_lists_a_series_shots(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-config"]) == 0

    assert (
        "    shots: wide, medium, low, doorway, detail, pov, high, gap, close, outside\n"
        in capsys.readouterr().out
    )


def test_a_scene_gets_its_shots_camera_or_the_default(config_dir: Path) -> None:
    _edit_series(config_dir, _set("visual_bible", "shots", {"wide": " from far away "}))
    bible = load_series(SERIES, config_dir).visual_bible

    assert bible.camera_for("wide") == "from far away"
    assert bible.camera_for(None) == bible.camera
    assert bible.camera_for("detail") == bible.camera  # unknown: the bible's camera


def test_check_config_fails_on_a_missing_font(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit_series(config_dir, _set("captions", "hook_font", "No Such Font"))

    assert main(["check-config", "--config-dir", str(config_dir)]) == 1
    assert "No Such Font" in capsys.readouterr().err


def test_topics_are_twenty_unique_entries() -> None:
    topics = load_topics(SERIES)

    assert len(topics) == 20
    assert len({t.lower() for t in topics}) == 20


def test_duplicate_topics_are_rejected(config_dir: Path) -> None:
    (config_dir / "topics" / f"{SERIES}.yaml").write_text(
        "topics: [comets, Comets]", encoding="utf-8"
    )

    with pytest.raises(ConfigError, match="unique"):
        load_topics(SERIES, config_dir)


def test_animation_defaults_to_the_hook_and_key_scenes() -> None:
    assert load_series("fact-of-day").animation.mode == "key"


def test_no_clip_budget_until_the_experiment_sets_one() -> None:
    assert load_channel().budget.max_video_cash_per_video_usd is None
