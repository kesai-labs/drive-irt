"""Sphinx configuration for the AlpaSim Metric research report."""

project = "AlpaSim Metric"
author = "Long Nguyen"
copyright = "2026, Long Nguyen"

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]

source_suffix = {".md": "markdown"}
master_doc = "index"

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
    "attrs_inline",
    "attrs_block",
    "tasklist",
]
myst_heading_anchors = 3

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "AlpaSim Metric"
html_static_path = ["_static"]
html_show_sourcelink = False

html_theme_options = {
    "source_repository": "https://github.com/ln2697/alpasim-metric",
    "source_branch": "main",
    "source_directory": "report/",
}
