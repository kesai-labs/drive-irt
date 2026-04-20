"""Semantic color constants for plots.

Two-color palette keyed to the two sides of the IRT model:

- ``SUBJECT_COLOR`` — the subject side (the model / test-taker whose skill
  ``theta`` is being estimated). Deep blue.
- ``TASK_COLOR`` — the task side (the item / route whose difficulty
  ``b`` is being estimated). Deep red.

Strong, saturated hues, one per family. See ``.claude/docs/plotting.md``
for usage conventions.
"""

from __future__ import annotations

SUBJECT_COLOR = "#1F4E79"  # subject / model / skill side — deep blue
TASK_COLOR = "#C0504D"  # task / route / difficulty side — deep red
