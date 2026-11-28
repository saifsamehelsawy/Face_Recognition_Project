"""Vercel serverless Python entrypoint exposing the FastAPI application."""

from app.api import app

__all__ = ["app"]
