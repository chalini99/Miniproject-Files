"""Unit tests for src.preprocessing.normalizer."""

import pytest

from src.preprocessing.normalizer import normalize_text


def test_lowercase_normalization() -> None:
    assert normalize_text("Hello WORLD Python") == "hello world python"


def test_unicode_normalization() -> None:
    # Full-width ASCII, ligatures, and decomposed combining marks -> NFKC
    raw = "ＦullWidth ﬁle cafe\u0301 ²"
    normalized = normalize_text(raw)
    assert normalized == "fullwidth file café 2"


def test_urls_and_emails_removed() -> None:
    raw = (
        "Contact Alice.Smith@Example.EDU or visit https://example.com/docs?q=1 "
        "and www.python.org for details."
    )
    assert normalize_text(raw) == "contact or visit and for details"


def test_punctuation_and_whitespace_handling() -> None:
    raw = "  Hello,   WORLD!! \n\t What's   up? --- [v2] (ok)  "
    assert normalize_text(raw) == "hello world what s up v2 ok"


def test_preserves_alphanumeric_and_decimal_numbers() -> None:
    raw = "Python 3.11 runs 3D graphics on X11 and 486DX2 in 2026."
    assert normalize_text(raw) == "python 3.11 runs 3d graphics on x11 and 486dx2 in 2026"


def test_empty_and_malformed_inputs() -> None:
    assert normalize_text("") == ""
    assert normalize_text("   \t\n  ") == ""
    assert normalize_text("!!!---???") == ""
    assert normalize_text(None) == ""
    assert normalize_text(b"Hello\x80World") == "hello world"
    assert normalize_text("bad\x00control\ud800char") == "bad control char"


def test_invalid_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        normalize_text(12345)  # type: ignore[arg-type]
