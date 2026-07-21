"""Text cleaning utilities."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass
class CleanerConfig:
    """Configuration for text cleaning."""

    lowercase: bool = False
    strip_whitespace: bool = True
    normalize_unicode: bool = True
    remove_urls: bool = True
    remove_emails: bool = False
    max_chars: int = 4096


class TextCleaner:
    """Normalize and sanitize raw prompt text."""

    _URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    _EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
    _WHITESPACE_PATTERN = re.compile(r"\s+")

    def __init__(self, config: CleanerConfig | None = None) -> None:
        self.config = config or CleanerConfig()

    def clean(self, text: str) -> str:
        """Apply configured cleaning steps to input text."""
        if not text:
            return ""

        cleaned = text
        if self.config.normalize_unicode:
            cleaned = unicodedata.normalize("NFKC", cleaned)
        if self.config.remove_urls:
            cleaned = self._URL_PATTERN.sub("", cleaned)
        if self.config.remove_emails:
            cleaned = self._EMAIL_PATTERN.sub("", cleaned)
        if self.config.strip_whitespace:
            cleaned = self._WHITESPACE_PATTERN.sub(" ", cleaned).strip()
        if self.config.lowercase:
            cleaned = cleaned.lower()
        if self.config.max_chars > 0:
            cleaned = cleaned[: self.config.max_chars]
        return cleaned
