"""Shared fixtures: the real prompt bank and config, so tests exercise the shipped assets."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config, load_config
from src.prompts import PromptBank, load_prompt_bank

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(ROOT / "config.yaml")


@pytest.fixture(scope="session")
def bank() -> PromptBank:
    return load_prompt_bank(ROOT / "prompts")
