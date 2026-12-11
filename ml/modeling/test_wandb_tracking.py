"""Tests for wandb_tracking.start_run: when a W&B run starts and with which settings.

No network: a fake `wandb` module records the arguments passed to wandb.init.
"""
import sys
import types

import pytest

from wandb_tracking import start_run

WANDB_VARS = ["WANDB_ENABLED", "WANDB_MODE", "WANDB_API_KEY",
              "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_RUN_GROUP"]


@pytest.fixture
def fake_wandb(monkeypatch):
    """Clear all W&B settings and replace the wandb module with a fake."""
    for name in WANDB_VARS:
        monkeypatch.delenv(name, raising=False)
    calls = []
    fake = types.SimpleNamespace(init=lambda **kwargs: calls.append(kwargs) or "fake-run")
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return calls


def test_no_key_means_no_run(fake_wandb):
    assert start_run(job_type="train", config={}) is None
    assert fake_wandb == []


@pytest.mark.parametrize("value", ["0", "false", "No", " off "])
def test_disabled_by_wandb_enabled(fake_wandb, monkeypatch, value):
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WANDB_ENABLED", value)
    assert start_run(job_type="train", config={}) is None
    assert fake_wandb == []


def test_disabled_by_wandb_mode(fake_wandb, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert start_run(job_type="train", config={}) is None
    assert fake_wandb == []


def test_key_starts_online_run_with_defaults(fake_wandb, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    run = start_run(job_type="train-cnn", config={"epochs": 3})
    assert run == "fake-run"
    assert fake_wandb == [{
        "project": "converter-iq",
        "entity": "chingc28-harvard-university",
        "group": None,
        "job_type": "train-cnn",
        "config": {"epochs": 3},
    }]


def test_offline_mode_without_key_and_custom_settings(fake_wandb, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_PROJECT", "my-project")
    monkeypatch.setenv("WANDB_ENTITY", "my-team")
    monkeypatch.setenv("WANDB_RUN_GROUP", "model-comparison")
    start_run(job_type="evaluate-cnn", config={})
    (kwargs,) = fake_wandb
    assert kwargs["mode"] == "offline"
    assert kwargs["project"] == "my-project"
    assert kwargs["entity"] == "my-team"
    assert kwargs["group"] == "model-comparison"
