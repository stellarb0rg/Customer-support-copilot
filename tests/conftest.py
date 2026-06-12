"""
tests/conftest.py — Shared pytest fixtures.

Sets OPENAI_API_KEY before any module that imports app.config is loaded,
so tests don't fail with a ValidationError for missing required settings.
"""

import os
import pytest
from hypothesis import settings, HealthCheck

# Ensure the env var is set before anything imports app.config.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

# Global Hypothesis profile — used by all property-based tests.
settings.register_profile(
    "ci",
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)
settings.load_profile("ci")
