"""Export PNG outputs from a Jupyter notebook as cell_{N}.png files.

Usage:
    python scripts/export_notebook_figures.py <notebook.ipynb> <output_dir>

N is the positional (0-indexed) cell number. Cells with multiple image outputs
are written as cell_{N}.png, cell_{N}_1.png, cell_{N}_2.png, etc.
"""

import base64
import json
import sys
from pathlib import Path


def main() -> None:
    nb_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = json.loads(nb_path.read_text())
    written: list[str] = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        img_idx = 0
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" not in data:
                continue
            suffix = "" if img_idx == 0 else f"_{img_idx}"
            fname = f"cell_{i}{suffix}.png"
            (out_dir / fname).write_bytes(base64.b64decode(data["image/png"]))
            written.append(fname)
            img_idx += 1

    print(f"wrote {len(written)} figure(s) to {out_dir}:")
    for name in written:
        print(f"  {name}")


if __name__ == "__main__":
    main()
