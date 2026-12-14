"""Google Earth Engine authentication and initialization helpers."""

from __future__ import annotations

import os
from pathlib import Path

import ee
from dotenv import load_dotenv


def get_credentials_path() -> Path:
    """Return the standard local Earth Engine credentials file path."""
    return Path.home() / ".config" / "earthengine" / "credentials"


def check_credentials_file() -> bool:
    """Check whether Earth Engine credentials exist locally without reading token contents."""
    creds_path = get_credentials_path()
    return creds_path.is_file() and creds_path.stat().st_size > 0


def resolve_project_id(project_id: str | None = None) -> str | None:
    """Load ``.env`` if present and resolve the GCP project ID for Earth Engine."""
    load_dotenv(override=False)
    candidate = project_id if project_id is not None else os.getenv("EE_PROJECT_ID")
    if candidate is None:
        return None
    cleaned = candidate.strip()
    if not cleaned or cleaned == "your-gcp-project-id":
        return None
    return cleaned


def init_earth_engine(project_id: str | None = None) -> str | None:
    """Initialize the Google Earth Engine Python client safely.

    Args:
        project_id: Optional Google Cloud Project ID. If omitted, reads ``EE_PROJECT_ID``
            from environment variables or ``.env``.

    Returns:
        The resolved GCP project ID (or ``None`` if initialized without an explicit project).

    Raises:
        RuntimeError: With actionable instructions if credentials or project ID are missing.
    """
    resolved_project = resolve_project_id(project_id)

    try:
        if resolved_project:
            ee.Initialize(project=resolved_project)
        else:
            ee.Initialize()
        return resolved_project
    except Exception as exc:
        has_creds = check_credentials_file()
        hints: list[str] = []
        if not has_creds:
            hints.append(
                "1. Credentials GEE belum ditemukan. Jalankan: `uv run earthengine authenticate`"
            )
        else:
            hints.append("1. File credentials GEE lokal sudah terdeteksi.")

        if not resolved_project:
            hints.append(
                "2. `EE_PROJECT_ID` belum diatur. Salin `.env.example` menjadi `.env` "
                "lalu isi `EE_PROJECT_ID=<gcp-project-id-anda>` (atau set via `--project`)."
            )
        else:
            hints.append(
                f"2. Pastikan project `{resolved_project}` sudah mengaktifkan Earth Engine API "
                "di Google Cloud Console."
            )

        detail = "\n".join(hints)
        raise RuntimeError(
            f"Gagal inisialisasi Google Earth Engine ({exc}).\n{detail}"
        ) from exc
