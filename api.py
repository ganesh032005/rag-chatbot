"""Web app and REST API.

Run:  uvicorn api:app      Interface: http://localhost:8000      API docs: http://localhost:8000/docs

Use a single worker process: rate limits and upload progress are kept in memory.
"""
from __future__ import annotations

import logging

from ragbot import get_settings
from server.app import create_app

settings = get_settings()
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
_logger = logging.getLogger("ragbot")
_logger.setLevel(settings.log_level.upper())
_logger.addHandler(_handler)
_logger.propagate = False

# Groq retries by itself when its rate limit is hit. Log that, because it makes answers slow.
_groq = logging.getLogger("groq")
_groq.addHandler(_handler)
_groq.setLevel(logging.INFO)

app = create_app(settings)
