"""Smoke tests for answer extraction (no GPU required)."""

from peft_slm.prompts import extract_answer, answers_match, format_chatml


def test_extract_gsm8k_hash():
    text = "First we add. #### 42"
    assert extract_answer(text) == "42"


def test_extract_boxed():
    text = "Therefore \\boxed{128}."
    assert extract_answer(text) == "128"


def test_format_chatml():
    s = format_chatml("Hi", "Bye")
    assert "<|im_start|>user" in s
    assert "<|im_start|>assistant" in s


def test_answers_match():
    assert answers_match("42", "42")
    assert not answers_match("41", "42")
