"""Regenerate report metrics, vector figures, LaTeX, and REPORT.pdf."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(list(args), cwd=root, check=True)


run(sys.executable, "scripts/make_report_assets.py", "--plots-only")
run(sys.executable, "scripts/render_report.py")
run("pdflatex", "-interaction=nonstopmode", "-halt-on-error", "REPORT.tex")
run("pdflatex", "-interaction=nonstopmode", "-halt-on-error", "REPORT.tex")
run(sys.executable, "scripts/check_report_numbers.py")
print(root / "REPORT.pdf")
