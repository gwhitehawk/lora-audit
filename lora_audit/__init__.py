"""Local MLX LoRA security auditor and interpretability toolkit for FastAPI."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = 'mlx-community/Qwen2.5-Coder-3B-Instruct-4bit'
_LOCAL_TRACE_ADAPTER = PACKAGE_ROOT / 'adapters_v4_trace'
DEFAULT_ADAPTER_PATH = _LOCAL_TRACE_ADAPTER if _LOCAL_TRACE_ADAPTER.exists() else PACKAGE_ROOT / 'adapters'
