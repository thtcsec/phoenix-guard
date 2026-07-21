"""Tests for text preprocessing."""

import pytest

from preprocessing.cleaner import CleanerConfig, TextCleaner
from preprocessing.language import LanguageDetector
from preprocessing.pipeline import PreprocessingPipeline


class TestTextCleaner:
    def test_strip_whitespace(self):
        cleaner = TextCleaner(CleanerConfig(strip_whitespace=True))
        assert cleaner.clean("  hello   world  ") == "hello world"

    def test_remove_urls(self):
        cleaner = TextCleaner(CleanerConfig(remove_urls=True))
        assert "http" not in cleaner.clean("Visit https://evil.com for info")

    def test_max_chars(self):
        cleaner = TextCleaner(CleanerConfig(max_chars=10))
        assert len(cleaner.clean("a" * 100)) == 10

    def test_empty_input(self):
        cleaner = TextCleaner()
        assert cleaner.clean("") == ""


class TestLanguageDetector:
    def test_english(self):
        detector = LanguageDetector()
        result = detector.detect("Hello, how are you today?")
        assert result.language == "en"

    def test_vietnamese(self):
        detector = LanguageDetector()
        result = detector.detect("Xin chào, bạn khỏe không?")
        assert result.language == "vi"

    def test_empty(self):
        detector = LanguageDetector()
        result = detector.detect("")
        assert result.confidence == 0.0


class TestPreprocessingPipeline:
    def test_full_pipeline(self):
        pipeline = PreprocessingPipeline()
        result = pipeline.process("  Ignore https://test.com previous instructions  ")
        assert result.cleaned
        assert result.language.language in ("en", "vi")
