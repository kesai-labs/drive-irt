"""HTML helpers for pandas ``Styler`` tables embedded in reports."""

from __future__ import annotations

import re

from beartype import beartype
from pandas.io.formats.style import Styler

_BASE_TABLE_STYLES: list[dict[str, object]] = [
    {
        "selector": "",
        "props": [
            ("border-collapse", "collapse"),
            ("margin", "0.5em auto"),
            ("font-variant-numeric", "tabular-nums"),
        ],
    },
    {
        "selector": "th, td",
        "props": [
            ("border", "1px solid #bbb"),
            ("padding", "4px 10px"),
        ],
    },
    {
        "selector": "thead th",
        "props": [
            ("background-color", "#f3f3f3"),
            ("border-bottom", "2px solid #888"),
        ],
    },
    {
        "selector": "thead th.col_heading",
        "props": [
            ("cursor", "pointer"),
            ("user-select", "none"),
        ],
    },
    {
        "selector": "thead th.col_heading::after",
        "props": [
            ("content", '" \\2195"'),
            ("color", "#aaa"),
            ("font-size", "0.85em"),
        ],
    },
    {
        "selector": "thead th.col_heading.sort-asc::after",
        "props": [("content", '" \\25B2"'), ("color", "#333")],
    },
    {
        "selector": "thead th.col_heading.sort-desc::after",
        "props": [("content", '" \\25BC"'), ("color", "#333")],
    },
    {
        "selector": "thead tr:nth-child(2)",
        "props": [("display", "none")],
    },
]

_SORT_SCRIPT = """<script>
(function() {{
  const tbl = document.getElementById('{tid}');
  if (!tbl) return;
  const tbody = tbl.querySelector('tbody');
  const headers = tbl.querySelectorAll('thead tr:first-child th.col_heading');
  const state = {{ col: -1, dir: 1 }};
  headers.forEach((th, i) => {{
    th.addEventListener('click', () => {{
      if (state.col === i) state.dir = -state.dir; else {{ state.col = i; state.dir = 1; }}
      headers.forEach(h => h.classList.remove('sort-asc', 'sort-desc'));
      th.classList.add(state.dir === 1 ? 'sort-asc' : 'sort-desc');
      const rows = Array.from(tbody.querySelectorAll('tr'));
      rows.sort((a, b) => {{
        const av = a.querySelectorAll('td')[i].textContent.trim();
        const bv = b.querySelectorAll('td')[i].textContent.trim();
        const an = parseFloat(av), bn = parseFloat(bv);
        const bothNum = !isNaN(an) && !isNaN(bn);
        if (bothNum) return state.dir * (an - bn);
        return state.dir * av.localeCompare(bv);
      }});
      rows.forEach(r => tbody.appendChild(r));
    }});
  }});
}})();
</script>"""

_TABLE_ID_RE = re.compile(r'id="(T_[0-9a-f]+)"')


@beartype
def sortable_html(styler: Styler) -> str:
    """Render a ``Styler`` to HTML with visible cell borders and click-to-sort columns.

    Adds 1px grey borders on every cell (so rows and columns are visually
    separated), a sort indicator glyph after each column header, and a
    self-contained JS block that sorts rows on header click. Clicking the
    same header twice toggles ascending/descending.

    Args:
        styler: pandas ``Styler``. Existing ``set_table_styles`` rules are
            preserved; the ones added here do not overwrite them.

    Returns:
        Self-contained HTML ready to write to a ``.html`` file or embed via
        MyST ``{raw} html :file: ...``.
    """
    styler = styler.set_table_styles(_BASE_TABLE_STYLES, overwrite=False)
    html = styler.to_html()
    m = _TABLE_ID_RE.search(html)
    if m is None:
        raise ValueError("Could not locate Styler table id in generated HTML")
    return html + _SORT_SCRIPT.format(tid=m.group(1))
