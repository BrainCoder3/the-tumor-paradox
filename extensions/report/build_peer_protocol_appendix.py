"""Convert the supplementary Markdown into the reference report's LaTeX style."""

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
SCRATCH = ROOT / ".venv/report-build"


def breakable_paths(match):
    value = match.group(1)
    if re.fullmatch(r"[0-9a-f]{40,64}", value):
        parts = [value[i : i + 8] for i in range(0, len(value), 8)]
        return r"\allowbreak\texttt{" + r"\allowbreak{}".join(parts) + "}"
    if "/" in value or ".py" in value or r"\_" in value:
        return r"\path{" + value.replace(r"\_", "_") + "}"
    return match.group(0)


def main():
    original = (REPORT / "peer_extension.tex").read_text(encoding="utf-8")
    preamble = original.split(r"\section{Additional evaluation protocol}", 1)[0]
    preamble = preamble.replace("Appendix D", "Appendix E").replace("supplementD", "supplementE")
    preamble = preamble.replace(r"\setcounter{chapter}{4}", r"\setcounter{chapter}{5}")
    preamble = preamble.replace(r"\setcounter{page}{59}", r"\setcounter{page}{72}")
    preamble = preamble.replace(
        "Additional experiments and methodological extensions",
        "Reconstructed protocol and independent sensitivity analysis",
    )
    preamble = preamble.replace(
        "Additional Experiments and Methodological Extensions",
        "Reconstructed Protocol and Independent Sensitivity Analysis",
    )
    body = subprocess.check_output(
        [
            "pandoc",
            str(REPORT / "PEER_PROTOCOL_EXTENSION.md"),
            "--from",
            "markdown",
            "--to",
            "latex",
            "--wrap=none",
        ],
        cwd=ROOT,
        encoding="utf-8",
    )
    body = body.replace(r"\begin{figure}", r"\begin{figure}[H]")
    # Markdown links resolve from report/ on GitHub; LaTeX is compiled from ROOT.
    body = body.replace("{latex/assets/", "{report/latex/assets/")
    body = re.sub(r"\\texttt\{([^{}]+)\}", breakable_paths, body)
    index = r"""
\clearpage
\section{Supplementary figures and tables}
\begingroup
\small
\subsection*{Figures}
\makeatletter
\@starttoc{lof}
\makeatother
\subsection*{Tables}
\makeatletter
\@starttoc{lot}
\makeatother
\endgroup
"""
    (REPORT / "peer_protocol_appendix.tex").write_text(
        preamble + body + "\n" + index + "\n\\end{document}\n", encoding="utf-8"
    )
    print(REPORT / "peer_protocol_appendix.tex")


if __name__ == "__main__":
    main()
