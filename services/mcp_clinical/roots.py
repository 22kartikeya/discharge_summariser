"""MCP Roots helpers — authorize folders and prevent path traversal."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from discharge_ai.infra.config import get_settings


class RootsError(Exception):
    """Raised when Roots are missing or a path escapes the authorized root."""


def default_roots_uri() -> str:
    """Canonical Roots URI from settings (file://…/data/input)."""
    return get_settings().roots_uri


def default_roots_path() -> Path:
    return get_settings().abs_path(get_settings().paths.data_input)


def uri_to_path(uri: str) -> Path:
    """Convert file:// URI to an absolute Path."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise RootsError(f"Unsupported root scheme (expected file://): {uri}")
    # Handle file:///path and file://localhost/path
    path = unquote(parsed.path)
    if not path:
        raise RootsError(f"Empty file URI path: {uri}")
    return Path(path).resolve()


def roots_from_mcp_list(roots: list[Any]) -> list[Path]:
    """Normalize MCP Root objects / URIs into absolute Paths."""
    paths: list[Path] = []
    for root in roots:
        uri = getattr(root, "uri", None) or (root.get("uri") if isinstance(root, dict) else root)
        if uri is None:
            continue
        paths.append(uri_to_path(str(uri)))
    return paths


def ensure_under_root(path: Path | str, root: Path) -> Path:
    """Resolve `path` and require it stays inside `root` (FA5 Path.relative_to check)."""
    root_resolved = root.resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (root_resolved / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise RootsError(
            f"PATH_TRAVERSAL: '{path}' is outside authorized root '{root_resolved}'"
        ) from exc
    return candidate


def pick_primary_root(root_paths: list[Path] | None = None) -> Path:
    """Prefer configured data/input root; fall back to first client-declared root."""
    configured = default_roots_path()
    if root_paths:
        for p in root_paths:
            if p.resolve() == configured.resolve():
                return configured
        # Client declared a different authorized folder — still honor it if it exists
        return root_paths[0].resolve()
    if not configured.exists():
        raise RootsError(f"ROOTS_DENIED: configured input root missing: {configured}")
    return configured
