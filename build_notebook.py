"""Made with AI."""

import re
from pathlib import Path

import nbformat as nbf

# chronological order of the parts of the report
PARTS = [
    "report/blabla.md",
    "report/01_methods.md",
    "src/charged/common.py",
    "src/charged/particle_2d.py",
    "src/charged/tokamak.py",
    "src/charged/reference.py",
    "src/charged/boris.py",
    "src/charged/rk4.py",
    "src/charged/multistep.py",
    "experiments/a_long_time.py",
    "report/a_discussion.md",
    "experiments/b_order.py",
    "report/b_discussion.md",
    "experiments/c_explore.py",
    "report/c_discussion.md",
    "report/99_conclusion.md",
]

ROOT = Path(__file__).parent


def py_to_cells(text):
    # re.split with a group gives [before, header1, body1, header2, body2, ...]
    parts = re.split(r"^# %%(.*)$", text, flags=re.MULTILINE)
    chunks = [("", parts[0])] + list(zip(parts[1::2], parts[2::2]))

    cells = []
    for header, body in chunks:
        lines = body.strip("\n").splitlines()
        if "[markdown]" in header:
            md = "\n".join(re.sub(r"^# ?", "", line) for line in lines)
            cells.append(nbf.v4.new_markdown_cell(md.strip()))
        else:
            code = "\n".join(
                line for line in lines
                if not line.startswith(("from charged", "import charged"))
            )
            if code.strip():
                cells.append(nbf.v4.new_code_cell(code.strip()))
    return cells


def main():
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_code_cell("%matplotlib inline"))
    for part in PARTS:
        text = (ROOT / part).read_text(encoding="utf-8")
        if part.endswith(".md"):
            nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))
        else:
            nb.cells.extend(py_to_cells(text))

    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, ROOT / "report.ipynb")
    print(f"Wrote report.ipynb ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
