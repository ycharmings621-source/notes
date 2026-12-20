# -*- coding: utf-8 -*-
"""Build the local copy of part_2.ipynb from part2_content.md."""
import json
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent
content = (BASE / "part2_content.md").read_text(encoding="utf-8")
chunks = [chunk.strip() for chunk in content.split("<!--CELL-->") if chunk.strip()]

metadata = {
    "kernelspec": {
        "display_name": "Python 3 (MUSA)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.10.12",
    },
}

cells = []
for chunk in chunks:
    cells.append(
        {
            "cell_type": "markdown",
            "id": str(uuid.uuid4()),
            "metadata": {},
            "source": chunk.splitlines(keepends=True),
        }
    )

notebook = {
    "cells": cells,
    "metadata": metadata,
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = BASE / "part_2.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out} with {len(cells)} markdown cells")
