"""Language detection for Vietnamese/English prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class LanguageResult:
    """Language detection result."""

    language: str
    confidence: float


class LanguageDetector:
    """Lightweight language detector optimized for VI/EN."""

    _VI_DIACRITICS = re.compile(
        r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩ"
        r"òóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨ"
        r"ÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
    )
    _VI_WORDS = {
        "và", "của", "là", "có", "không", "một", "cho", "với", "này",
        "được", "trong", "như", "tôi", "bạn", "họ", "người", "khi",
    }

    def __init__(self, default_language: str = "en") -> None:
        self.default_language = default_language

    def detect(self, text: str) -> LanguageResult:
        """Detect language using heuristic rules (fast, no external deps)."""
        if not text or not text.strip():
            return LanguageResult(language=self.default_language, confidence=0.0)

        vi_score = 0.0
        if self._VI_DIACRITICS.search(text):
            vi_score += 0.6

        words = set(re.findall(r"\b\w+\b", text.lower()))
        vi_word_hits = len(words & self._VI_WORDS)
        vi_score += min(vi_word_hits * 0.1, 0.4)

        if vi_score >= 0.5:
            return LanguageResult(language="vi", confidence=min(vi_score, 1.0))
        return LanguageResult(language="en", confidence=1.0 - vi_score)

    def detect_with_underthesea(self, text: str) -> LanguageResult:
        """Optional underthesea-based detection for Vietnamese text."""
        try:
            from underthesea import lang_detect

            lang = lang_detect(text)
            if lang in ("vi", "en"):
                return LanguageResult(language=lang, confidence=0.95)
        except (ImportError, Exception):
            pass
        return self.detect(text)
