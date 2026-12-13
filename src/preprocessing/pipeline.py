"""Configurable end-to-end NLP preprocessing pipeline for MINISEARCH AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.preprocessing.lemmatizer import DEFAULT_POS, lemmatize_tokens
from src.preprocessing.normalizer import normalize_text
from src.preprocessing.stemmer import stem_tokens
from src.preprocessing.stopwords import remove_stopwords
from src.preprocessing.tokenizer import tokenize


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration options controlling each stage of text preprocessing."""

    lowercase: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_stopwords: bool = True
    custom_stopwords: frozenset[str] | None = None
    apply_stemming: bool = True
    apply_lemmatization: bool = True
    lemmatizer_pos: str = DEFAULT_POS


@dataclass(frozen=True)
class PreprocessingResult:
    """Distinct, non-overwriting preprocessing output variants for a document."""

    normalized_text: str
    tokens: list[str]
    filtered_tokens: list[str]
    stemmed_tokens: list[str]
    lemmatized_tokens: list[str]

    def to_dict(self) -> dict[str, object]:
        """Serialize the preprocessing result into plain Python types."""
        return asdict(self)


def preprocess_text(
    raw_text: str | bytes | None,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Run the full preprocessing pipeline and return all five separate variants.

    Variants produced:
        - ``normalized_text``: Normalized string output.
        - ``tokens``: Tokens without stop-word removal.
        - ``filtered_tokens``: Tokens after configurable stop-word removal.
        - ``stemmed_tokens``: Porter-stemmed tokens derived from ``filtered_tokens``.
        - ``lemmatized_tokens``: WordNet-lemmatized tokens derived from ``filtered_tokens``.
    """
    cfg = config if config is not None else PreprocessingConfig()

    normalized_text = normalize_text(
        raw_text,
        lowercase=cfg.lowercase,
        remove_urls=cfg.remove_urls,
        remove_emails=cfg.remove_emails,
    )
    tokens = tokenize(normalized_text)
    filtered_tokens = remove_stopwords(
        tokens,
        enabled=cfg.remove_stopwords,
        stopwords=cfg.custom_stopwords,
    )
    stemmed_tokens = stem_tokens(filtered_tokens) if cfg.apply_stemming else []
    lemmatized_tokens = (
        lemmatize_tokens(filtered_tokens, pos=cfg.lemmatizer_pos)
        if cfg.apply_lemmatization
        else []
    )

    return PreprocessingResult(
        normalized_text=normalized_text,
        tokens=list(tokens),
        filtered_tokens=list(filtered_tokens),
        stemmed_tokens=list(stemmed_tokens),
        lemmatized_tokens=list(lemmatized_tokens),
    )
