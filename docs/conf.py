"""
Configuration of the documentation site (Sphinx).

Build it with `uv run --group docs sphinx-build -W docs docs/_build`.
"""

import re
from importlib.metadata import version as package_version

project = "cmpool"
author = "Luke Kurlandski"
project_copyright = "Luke Kurlandski"
release = version = package_version("cmpool")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
]
exclude_patterns = ["_build"]
# Docstrings write code in single backticks, as in Markdown.
default_role = "literal"

# Pages link to sections by the anchors GitHub gives them, so the same files work in both places.
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_default_options = {"members": True}
napoleon_use_ivar = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

html_theme = "furo"
html_title = "cmpool"


def _escape_stars(app, what, name, obj, options, lines) -> None:
    """Docstrings write products and shapes, e.g. (B, C, *N), with bare stars."""
    text = "\n".join(lines)
    parts = re.split(r"(``.*?``|`[^`]*`)", text, flags=re.S)
    parts[::2] = [part.replace("*", r"\*") for part in parts[::2]]
    lines[:] = "".join(parts).split("\n")


def setup(app) -> None:
    app.connect("autodoc-process-docstring", _escape_stars, priority=400)  # before napoleon
