"""The Readme tab: static help text read from readme.md next to this module."""

from __future__ import annotations

from pathlib import Path

README_PATH = Path(__file__).with_name("readme.md")


def render_readme_tab(tab):
    """Show the README text (Markdown) in ``tab``."""
    tab.markdown(README_PATH.read_text(encoding="utf-8"))
