"""Verify the built Web Studio static SPA bundle and every referenced asset exist on disk."""

from __future__ import annotations

import re
from pathlib import Path


def test_static_bundle_index_and_referenced_assets_exist() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    static_dir = repo_root / "src" / "eval_studio" / "web" / "static"
    index_html = static_dir / "index.html"
    assert index_html.is_file(), f"Missing built SPA index.html at {index_html}"

    html_text = index_html.read_text(encoding="utf-8")
    assert 'name="eval-studio-token"' in html_text

    asset_refs = re.findall(r'(?:src|href)=["\'](\.?/assets/[^"\']+)["\']', html_text)
    assert asset_refs, "index.html must reference at least one built ./assets/* or /assets/* file"

    for ref in asset_refs:
        rel = ref.lstrip("./")
        asset_path = (static_dir / rel).resolve()
        assert asset_path.is_relative_to(static_dir.resolve())
        assert asset_path.is_file(), f"Referenced SPA asset missing on disk: {asset_path}"
