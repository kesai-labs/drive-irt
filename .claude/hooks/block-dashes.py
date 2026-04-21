#!/usr/bin/env python3
"""PreToolUse hook: block writes containing em dash or en dash.

Reads Claude Code hook input (JSON) from stdin. Checks the fields a write/edit
would introduce (`content`, `new_string`, `new_source`). If any contains
U+2014 or U+2013, emits a deny decision pointing at .claude/docs/writing_style.md.
"""

import json
import sys

EM_DASH = "\u2014"
EN_DASH = "\u2013"

data = json.load(sys.stdin)
tool_input = data.get("tool_input", {})
written = (
    str(tool_input.get("content", ""))
    + str(tool_input.get("new_string", ""))
    + str(tool_input.get("new_source", ""))
)

if EM_DASH in written or EN_DASH in written:
    reason = (
        "Content contains em dash or en dash. "
        "Use period, comma, colon, or parentheses instead "
        "(per .claude/docs/writing_style.md)."
    )
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )
