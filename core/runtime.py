"""Workspace paths and runtime helpers for the FA-KeepLoRA submission.

Slimmed-down version of the parent project's `core/runtime.py`. The parent
module imports the from-scratch MiniMind model (`model.model_minimind`),
which is *not* part of the FA-KeepLoRA submission (we fine-tune Qwen2.5-
Coder-7B-Instruct via HuggingFace, not MiniMind). To keep this submission
self-contained, the MiniMind-specific pieces (`build_config`,
`checkpoint_path`, `state_path`, `DEFAULTS`, `DATASET_FILES`) are removed;
only the path constants and `ensure_workspace` remain, which are the only
symbols the FA-KeepLoRA trainer scripts import from this module.
"""
import os
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUT_DIR = ROOT_DIR / "out"
MODEL_DIR = ROOT_DIR / "model"
DOCS_DIR = CORE_DIR / "docs"


def configure_domestic_mirrors() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("MODELSCOPE_DOMAIN", "www.modelscope.cn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def ensure_workspace() -> None:
    configure_domestic_mirrors()
    for path in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUT_DIR, DOCS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"