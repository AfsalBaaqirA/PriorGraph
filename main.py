"""Vercel FastAPI entrypoint shim (default location: project root ``main.py``).

The real app lives in ``src/api.py``; Vercel also discovers it via
``[tool.vercel] entrypoint`` in ``pyproject.toml``. This shim is a fallback so
the app is found even without that config. Local/container runs keep using
``uvicorn src.api:app``.
"""
from src.api import app

__all__ = ["app"]
