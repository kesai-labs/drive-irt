"""Sphinx configuration for the Alpasim Metric documentation."""

project = "Alpasim Metric"
author = "Long Nguyen"
copyright = "2026, Long Nguyen"

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
    "sphinxcontrib.bibtex",
    "matplotlib.sphinxext.plot_directive",
]

plot_include_source = False
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 144)]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "label"

suppress_warnings = ["bibtex.duplicate_label", "bibtex.duplicate_citation"]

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
myst_dmath_double_inline = True

numfig = True
math_number_all = True
math_eqref_format = "Eq. {number}"
math_numfig = True

mathjax3_config = {
    "tex": {
        "tags": "all",
    },
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_includes"]

html_theme = "sphinx_book_theme"
html_title = "Alpasim Metric"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False

html_theme_options = {
    "repository_url": "https://github.com/ln2697/alpasim-metric",
    "repository_branch": "main",
    "path_to_docs": "docs/",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_source_button": False,
    "use_issues_button": False,
    "use_download_button": False,
    "use_fullscreen_button": False,
    "navigation_with_keys": True,
    "show_toc_level": 2,
    "use_sidenotes": True,
}
