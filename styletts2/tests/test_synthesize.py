"""Tests for building synthesis entries from --text and --filelist input."""

import pytest


def test_build_text_entries_basic():
    from styletts2.core.synthesize import build_text_entries

    entries = build_text_entries(
        ["Hello world", "How are you?"],
        "ref.wav",
        "LJ",
        "eng",
        5,
        1.0,
        0.3,
        0.7,
    )
    assert len(entries) == 2
    assert entries[0]["raw_text"] == "Hello world"
    assert entries[0]["basename"] == "Hello-world"
    assert entries[0]["speaker"] == "LJ"
    assert entries[0]["language"] == "eng"
    assert entries[0]["reference"] == "ref.wav"
    assert entries[1]["reference"] == "ref.wav"


def test_build_filelist_entries_row_values_override_defaults():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [
        {
            "basename": "LJ050-0269",
            "characters": "This is a test.",
            "speaker": "LJ",
            "language": "eng",
            "reference_path": "row_ref.wav",
        }
    ]
    entries = build_filelist_entries(
        rows, "default_ref.wav", "default_speaker", "und", 5, 1.0, 0.3, 0.7
    )
    assert len(entries) == 1
    entry = entries[0]
    assert entry["basename"] == "LJ050-0269"
    assert entry["raw_text"] == "This is a test."
    assert entry["speaker"] == "LJ"
    assert entry["language"] == "eng"
    assert entry["reference"] == "row_ref.wav"


def test_build_filelist_entries_missing_columns_fall_back_to_defaults():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"phones": "DH IH S"}]
    entries = build_filelist_entries(
        rows, "default_ref.wav", "default_speaker", "und", 5, 1.0, 0.3, 0.7
    )
    entry = entries[0]
    assert entry["raw_text"] == "DH IH S"
    assert entry["speaker"] == "default_speaker"
    assert entry["language"] == "und"
    assert entry["reference"] == "default_ref.wav"
    # No basename column, so one is auto-generated from the text
    assert entry["basename"] == "DH-IH-S"


def test_build_filelist_entries_reference_alias_column():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"characters": "hi", "reference": "aliased_ref.wav"}]
    entries = build_filelist_entries(
        rows, None, "default_speaker", "und", 5, 1.0, 0.3, 0.7
    )
    assert entries[0]["reference"] == "aliased_ref.wav"


def test_build_filelist_entries_missing_text_column_raises():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"speaker": "LJ"}]
    with pytest.raises(ValueError):
        build_filelist_entries(
            rows, "default_ref.wav", "default_speaker", "und", 5, 1.0, 0.3, 0.7
        )


def test_build_filelist_entries_missing_reference_raises():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"characters": "hi"}]
    with pytest.raises(ValueError):
        build_filelist_entries(rows, None, "default_speaker", "und", 5, 1.0, 0.3, 0.7)


_CHUNK_TEXT = "This is chunk one. This is chunk two. This is chunk three."
_CHUNK_SPLIT_PARAMS = (10, 25, "!?.", ":;,")


def test_build_text_entries_chunks_long_text():
    from styletts2.core.synthesize import build_text_entries

    entries = build_text_entries(
        [_CHUNK_TEXT],
        "ref.wav",
        "LJ",
        "eng",
        5,
        1.0,
        0.3,
        0.7,
        split_text=True,
        split_params=_CHUNK_SPLIT_PARAMS,
    )
    assert len(entries) == 3
    assert [e["raw_text"] for e in entries] == [
        "This is chunk one.",
        "This is chunk two.",
        "This is chunk three.",
    ]
    # All chunks of the same input share one basename, so they can be
    # reassembled into a single output file.
    assert len({e["basename"] for e in entries}) == 1
    assert [e["is_last_input_chunk"] for e in entries] == [False, False, True]
    assert [e["index"] for e in entries] == [0, 0, 0]
    assert [e["chunk_index"] for e in entries] == [0, 1, 2]
    assert [e["space_after"] for e in entries] == [True, True, False]


def test_build_filelist_entries_chunks_long_text():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"basename": "row1", "characters": _CHUNK_TEXT}]
    entries = build_filelist_entries(
        rows,
        "default_ref.wav",
        "default_speaker",
        "und",
        5,
        1.0,
        0.3,
        0.7,
        split_text=True,
        split_params=_CHUNK_SPLIT_PARAMS,
    )
    assert len(entries) == 3
    assert all(e["basename"] == "row1" for e in entries)
    assert [e["is_last_input_chunk"] for e in entries] == [False, False, True]


def test_build_filelist_entries_no_chunking_by_default():
    from styletts2.core.synthesize import build_filelist_entries

    rows = [{"characters": _CHUNK_TEXT}]
    entries = build_filelist_entries(
        rows, "default_ref.wav", "default_speaker", "und", 5, 1.0, 0.3, 0.7
    )
    assert len(entries) == 1
    assert entries[0]["raw_text"] == _CHUNK_TEXT
    assert entries[0]["is_last_input_chunk"] is True


def _utterance(index, chunk_index, is_last_chunk, text, n_samples, space_after=True):
    import torch

    from styletts2.synthesis_types import Utterance

    return Utterance(
        index=index,
        chunk_index=chunk_index,
        is_last_chunk=is_last_chunk,
        space_after=space_after,
        text=text,
        basename="utt1",
        speaker="default",
        language="eng",
        wav=torch.zeros(1, n_samples),
        sample_rate=16000,
    )


def test_combine_and_write_chunks(tmp_path):
    import torchaudio

    from styletts2.core.synthesize import combine_utterance_chunks, write_utterances

    chunks = [
        _utterance(0, 0, False, "Chunk one.", 100),
        _utterance(0, 1, True, "Chunk two.", 150, space_after=False),
        _utterance(1, 0, True, "Other text.", 50, space_after=False),
    ]
    written = list(write_utterances(combine_utterance_chunks(chunks), tmp_path, 0))
    assert [u.text for u in written] == ["Chunk one. Chunk two.", "Other text."]
    assert [u.wav.shape[-1] for u in written] == [250, 50]
    assert written[0].is_last_chunk and written[0].chunk_index == 0

    files = list((tmp_path / "wav").glob("*.wav"))
    assert [f.name for f in files] == ["utt1--default--eng--ckpt=0--pred.wav"]
    waveform, _ = torchaudio.load(str(files[0]))
    # The second text has the same name, so it overwrote the first
    assert waveform.shape[-1] == 50


def test_combine_missing_last_chunk_raises():
    from styletts2.core.synthesize import combine_utterance_chunks

    chunks = [_utterance(0, 0, False, "Chunk one.", 100)]
    with pytest.raises(ValueError) as e:
        list(combine_utterance_chunks(chunks))
    assert "missing its last chunk" in str(e.value)


def test_write_chunk_raises(tmp_path):
    from styletts2.core.synthesize import write_utterances

    with pytest.raises(ValueError) as e:
        list(write_utterances([_utterance(0, 0, False, "Chunk.", 10)], tmp_path, 0))
    assert "combine_utterance_chunks" in str(e.value)


def _fake_synthesize_text(tokens, input_lengths, *, ref_s, lang_emb, **_kwargs):
    """10 samples per token, all equal to the reference's style + 0.1 * language."""
    import numpy as np

    value = ref_s[0, 0].item() + (0.1 * lang_emb.item() if lang_emb is not None else 0)
    return np.full(10 * tokens.size(1), value, dtype=np.float32)


def _stub_model():
    """A stand-in StyleTTS2 model, with a real config and a fake network.

    Its style for a reference is 0.001 * its number of mel frames.
    """
    from types import SimpleNamespace
    from unittest import mock

    import torch
    from everyvoice.config.text_config import LanguageBoundaries, Symbols, TextConfig
    from everyvoice.tests.stubs import TEST_CONTACT

    from styletts2.ev_config import StyleTTS2Config
    from styletts2.ev_config.translation import to_native_config

    text_config = TextConfig(
        symbols=Symbols(letters=list("abcdefghijklmnopqrstuvwxyz")),
        split_text=True,
        boundaries={"eng": LanguageBoundaries(), "fra": LanguageBoundaries()},
    )
    config = to_native_config(StyleTTS2Config(contact=TEST_CONTACT, text=text_config))
    return SimpleNamespace(
        config=config,
        lang2id={"eng": 0, "fra": 1},
        sr=config["preprocess_params"]["sr"],
        device=torch.device("cpu"),
        global_step_at_load=42,
        mode="second",
        _encode_reference=mock.Mock(
            side_effect=lambda mel: torch.full((1, 256), 0.001 * mel.shape[-1])
        ),
        _lang_emb=mock.Mock(side_effect=lambda langs: langs.float().view(1, 1)),
        _synthesize_text=mock.Mock(side_effect=_fake_synthesize_text),
    )


def _write_reference(path, model, seconds):
    """Write a reference wav: its style, from the stub model, depends on its length."""
    import numpy as np
    import soundfile as sf

    t = np.arange(int(seconds * model.sr)) / model.sr
    sf.write(path, 0.5 * np.sin(2 * np.pi * 220 * t), model.sr)
    return str(path)


def _entries(texts, reference="ref.wav", **kwargs):
    from styletts2.core.synthesize import build_text_entries

    return build_text_entries(
        texts,
        reference,
        "LJ",
        "eng",
        5,
        1.0,
        0.3,
        0.7,
        split_text=True,
        split_params=_CHUNK_SPLIT_PARAMS,
        **kwargs,
    )


def _encode(_model, text, _language, _text_representation):
    import torch

    if "bad" in text:
        raise ValueError("cannot encode")
    return torch.zeros((1, 5), dtype=torch.long)


def test_text_with_bad_chunk_is_skipped_whole():
    from unittest import mock

    import torch

    from styletts2.core.synthesize import encode_entries, text_to_wav_synthesis

    model = _stub_model()
    with (
        mock.patch("styletts2.utils.check_text_representation"),
        mock.patch("styletts2.utils.encode_text_for_inference", side_effect=_encode),
        mock.patch(
            "styletts2.core.synthesize.encode_reference",
            return_value=torch.zeros(1, 256),
        ) as encode_reference,
    ):
        entries = encode_entries(model, _entries(["Good one. Then bad.", "Good two."]))
        utterances = list(text_to_wav_synthesis(model, entries))
    assert [(u.index, u.text) for u in utterances] == [(1, "Good two.")]
    assert utterances[0].wav.shape == (1, 50)  # 5 tokens
    encode_reference.assert_called_once()


def test_encode_entries_rejects_unknown_language():
    from unittest import mock

    from styletts2.core.synthesize import encode_entries
    from styletts2.synthesis_types import SynthesisInput

    entries = _entries(["Hello.", SynthesisInput("Bonjour.", language="deu")])
    with (
        mock.patch("styletts2.utils.check_text_representation"),
        pytest.raises(ValueError) as e,
    ):
        encode_entries(_stub_model(), entries)
    assert "['deu']" in str(e.value)
    assert "['eng', 'fra']" in str(e.value)


def test_encode_entries_checks_text_representation():
    from unittest import mock

    from styletts2.core.synthesize import encode_entries

    with (
        mock.patch(
            "styletts2.utils.check_text_representation",
            side_effect=ValueError("incompatible"),
        ) as check,
        pytest.raises(ValueError) as e,
    ):
        encode_entries(_stub_model(), _entries(["Hello.", "World."]))
    assert str(e.value) == "incompatible"
    check.assert_called_once()  # once per distinct representation, not per text


def test_default_language():
    from styletts2.core.synthesize import default_language

    model = _stub_model()
    assert default_language(model, "fra") == "fra"
    assert default_language(model, None) == "eng"
    model.lang2id = {}
    with pytest.raises(ValueError) as e:
        default_language(model, None)
    assert "Cannot determine the default language" in str(e.value)


def test_build_text_entries_synthesis_input_overrides():
    from styletts2.synthesis_types import SynthesisInput

    entries = _entries(
        [
            "Plain text.",
            SynthesisInput(
                "Own settings.",
                speaker="S2",
                language="fra",
                basename="b2",
                reference="own.wav",
            ),
        ]
    )
    assert [e["speaker"] for e in entries] == ["LJ", "S2"]
    assert [e["language"] for e in entries] == ["eng", "fra"]
    assert [e["basename"] for e in entries] == ["Plain-text-", "b2"]
    assert [e["reference"] for e in entries] == ["ref.wav", "own.wav"]


def test_build_text_entries_missing_reference_raises():
    from styletts2.synthesis_types import SynthesisInput

    with pytest.raises(ValueError) as e:
        _entries([SynthesisInput("Has one.", reference="r.wav"), "Has none."], None)
    assert "No reference for text 1" in str(e.value)


def test_reference_style_is_used_as_is():
    from unittest import mock

    import torch

    from styletts2.core.synthesize import text_to_wav_synthesis

    model = _stub_model()
    style = torch.ones(1, 256)
    entries = [
        {**e, "tokens": torch.zeros((1, 5), dtype=torch.long)}
        for e in _entries(["Hello."], style)
    ]
    with mock.patch("styletts2.core.synthesize.encode_reference") as encode_reference:
        list(text_to_wav_synthesis(model, entries))
    encode_reference.assert_not_called()
    assert model._synthesize_text.call_args.kwargs["ref_s"] is style


def test_write_to_files_rejects_unsupported_formats_right_away(tmp_path):
    from styletts2.api import write_to_files

    # Raises before iterating, so before any utterance is needed
    with pytest.raises(ValueError) as e:
        write_to_files(iter([]), _stub_model(), tmp_path, ["wav", "textgrid"])
    assert str(e.value) == "StyleTTS2 can only write wav files for now, not: textgrid"
    assert list(write_to_files([], _stub_model(), tmp_path, ["wav"])) == []


_LONG_TEXT = (
    "This first sentence is long enough to need its own chunk of text, more or less."
    " Then a second sentence comes along, also quite long, to make a second chunk."
    " And finally, a third sentence closes this long text, so there are three chunks."
)


def _run_cli(model, tmp_path, args):
    """Run `styletts2 synthesize` on model, returning the CliRunner result."""
    from unittest import mock

    from typer.testing import CliRunner

    from styletts2.cli import app

    model_path = tmp_path / "model.ckpt"
    model_path.touch()
    with mock.patch("styletts2.cli.synthesize.load_model", return_value=model):
        return CliRunner().invoke(app, ["synthesize", str(model_path), *args])


def _written_files(output_dir):
    return {p.name: p.read_bytes() for p in (output_dir / "wav").glob("*.wav")}


@pytest.mark.parametrize("input_type", ["text", "filelist"])
def test_cli_and_api_write_the_same_files(tmp_path, input_type):
    from styletts2.api import synthesize_to_files
    from styletts2.synthesis_types import SynthesisInput

    model = _stub_model()
    ref_a = _write_reference(tmp_path / "a.wav", model, 0.25)
    ref_b = _write_reference(tmp_path / "b.wav", model, 0.5)
    if input_type == "text":
        texts: list = [_LONG_TEXT, "Short one."]
        cli_args = ["--text", _LONG_TEXT, "--text", "Short one."]
    else:
        texts = [
            SynthesisInput(
                "Row one, in French.",
                basename="row1",
                speaker="S1",
                language="fra",
                reference=ref_b,
            ),
            _LONG_TEXT,
        ]
        filelist = tmp_path / "filelist.psv"
        filelist.write_text(
            "basename|characters|speaker|language|reference\n"
            f"row1|Row one, in French.|S1|fra|{ref_b}\n"
            f"|{_LONG_TEXT}|||\n",
            encoding="utf8",
        )
        cli_args = ["--filelist", str(filelist)]

    result = _run_cli(
        model,
        tmp_path,
        [
            *cli_args,
            "--reference",
            ref_a,
            "-o",
            str(tmp_path / "cli"),
            "--output-type",
            "wav",
        ],
    )
    assert result.exit_code == 0, result.output
    synthesize_to_files(model, texts, tmp_path / "api", ["wav"], reference=ref_a)

    cli_files = _written_files(tmp_path / "cli")
    assert len(cli_files) == 2
    assert all("--ckpt=42--" in name for name in cli_files)
    assert cli_files == _written_files(tmp_path / "api")


def test_long_text_chunks_are_combined(tmp_path):
    from styletts2.api import synthesize

    model = _stub_model()
    ref = _write_reference(tmp_path / "ref.wav", model, 0.25)
    (utterance,) = synthesize(model, _LONG_TEXT, reference=ref)
    calls = model._synthesize_text.call_args_list
    assert len(calls) > 1
    assert utterance.text == _LONG_TEXT
    assert utterance.wav.shape[-1] == sum(10 * c.args[0].size(1) for c in calls)
    model._encode_reference.assert_called_once()


def test_filelist_rows_reach_the_model(tmp_path):
    import soundfile as sf

    from styletts2.core.synthesize import encode_reference

    model = _stub_model()
    ref_a = _write_reference(tmp_path / "a.wav", model, 0.25)
    ref_b = _write_reference(tmp_path / "b.wav", model, 0.5)
    filelist = tmp_path / "filelist.psv"
    filelist.write_text(
        "basename|characters|speaker|language|reference\n"
        f"own|Its own reference and language.|S1|fra|{ref_b}\n"
        "defaults|All the defaults.|||\n"
        f"again|The first reference again.|||{ref_b}\n",
        encoding="utf8",
    )
    result = _run_cli(
        model,
        tmp_path,
        [
            "--filelist",
            str(filelist),
            "--reference",
            ref_a,
            "-s",
            "S0",
            "-o",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert model._encode_reference.call_count == 2  # once per distinct reference

    style_a = encode_reference(model, ref_a)[0, 0].item()
    style_b = encode_reference(model, ref_b)[0, 0].item()
    assert style_a != pytest.approx(style_b, abs=0.005)
    expected = {
        "own--S1--fra--ckpt=42--pred.wav": style_b + 0.1,
        "defaults--S0--eng--ckpt=42--pred.wav": style_a,
        "again--S0--eng--ckpt=42--pred.wav": style_b,
    }
    files = sorted((tmp_path / "wav").glob("*.wav"))
    assert sorted(f.name for f in files) == sorted(expected)
    for f in files:
        wav, _ = sf.read(f)
        assert wav == pytest.approx(expected[f.name], abs=1e-4), f.name


def test_cli_skips_text_that_cannot_be_encoded(tmp_path):
    from everyvoice.tests.stubs import capture_logs, flatten_log

    model = _stub_model()
    ref = _write_reference(tmp_path / "ref.wav", model, 0.25)
    with capture_logs() as logs:
        result = _run_cli(
            model,
            tmp_path,
            [
                "--text",
                "Good.",
                "--text",
                "1234",
                "--reference",
                ref,
                "-o",
                str(tmp_path),
            ],
        )
    assert result.exit_code == 0, result.output
    assert "Skipping '1234'" in flatten_log("".join(logs))
    files = list((tmp_path / "wav").glob("*.wav"))
    assert [f.name for f in files] == ["Good---default--eng--ckpt=42--pred.wav"]


def test_simple_filenames(tmp_path):
    from styletts2.api import synthesize_to_files

    model = _stub_model()
    ref = _write_reference(tmp_path / "ref.wav", model, 0.25)
    synthesize_to_files(
        model, "Hello.", tmp_path, ["wav"], reference=ref, simple_filenames=True
    )
    assert [f.name for f in (tmp_path / "wav").glob("*.wav")] == ["Hello-.wav"]


@pytest.mark.parametrize("mode, warns", [("first", True), ("second", False)])
def test_load_model_warns_about_stage_1(tmp_path, mode, warns):
    from unittest import mock

    import torch
    from everyvoice.tests.stubs import capture_logs, flatten_log

    from styletts2.core.synthesize import load_model

    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": {}, "mode": mode}, path)
    model_class = mock.Mock()
    model = model_class.return_value
    model.on_load_checkpoint.side_effect = lambda c: setattr(model, "mode", c["mode"])
    with (
        mock.patch("styletts2.lightning.StyleTTS2", model_class),
        capture_logs() as logs,
    ):
        assert load_model(path, "cpu") is model
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once()
    assert ("stage 1 checkpoint" in flatten_log("".join(logs))) == warns
