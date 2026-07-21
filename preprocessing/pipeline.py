"""End-to-end preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from preprocessing.cleaner import CleanerConfig, TextCleaner
from preprocessing.language import LanguageDetector, LanguageResult


@dataclass
class PreprocessedText:
    """Output of the preprocessing pipeline."""

    original: str
    cleaned: str
    language: LanguageResult


class PreprocessingPipeline:
    """Chain text cleaning and language detection."""

    def __init__(
        self,
        cleaner_config: CleanerConfig | None = None,
        language: str = "auto",
    ) -> None:
        self.cleaner = TextCleaner(cleaner_config)
        self.language_mode = language
        self.detector = LanguageDetector()

    def process(self, text: str) -> PreprocessedText:
        """Clean text and detect language."""
        cleaned = self.cleaner.clean(text)

        if self.language_mode in ("vi", "en"):
            language = LanguageResult(language=self.language_mode, confidence=1.0)
        else:
            language = self.detector.detect(cleaned)

        return PreprocessedText(original=text, cleaned=cleaned, language=language)
