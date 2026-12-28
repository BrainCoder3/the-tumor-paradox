"""Recover an editable LaTeX manuscript from the available report and its appendices."""

import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

import fitz
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
OUTPUT = REPORT / "latex"
ASSETS = OUTPUT / "assets"
CHAPTERS = OUTPUT / "chapters"
BODY_COLOR = 0x222D36
HEADING_COLOR = 0x14273D
CAPTION = re.compile(r"^(Figure|Table)\s+([A-C0-9]+\.\d+)\s*:\s*(.+)")
SECTION = re.compile(r"^([A-C0-9]+(?:\.\d+)+)\s+(.+)")
PREFIXES = {
    "whole",
    "full",
    "patient",
    "slice",
    "tumor",
    "lesion",
    "expert",
    "class",
    "cross",
    "held",
    "pre",
    "post",
    "two",
    "three",
    "four",
    "five",
    "one",
    "high",
    "low",
    "non",
    "multi",
    "single",
    "out",
    "in",
    "between",
    "within",
    "area",
    "shape",
    "native",
    "image",
    "mask",
    "data",
    "per",
    "fixed",
    "paired",
    "class",
    "site",
    "fold",
    "time",
}
SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def normalize(text):
    return "".join(
        unicodedata.normalize("NFKC", c) if "\ufb00" <= c <= "\ufb06" else c for c in text
    ).replace("\u00ad", "")


def escape(text):
    return "".join(SPECIAL.get(c, c) for c in normalize(text)).replace("•", r"\textbullet{}")


def text_of(block):
    lines = [
        normalize("".join(span["text"] for span in line["spans"]).strip())
        for line in block["lines"]
    ]
    result = ""
    for line in lines:
        if not line:
            continue
        if result.endswith("-") and line[0].islower():
            previous = re.search(r"([A-Za-z]+)-$", result)
            if previous and previous.group(1).lower() not in PREFIXES:
                result = result[:-1] + line
            else:
                result += line
        else:
            result += (" " if result else "") + line
    return result


def typography(block):
    spans = [span for line in block["lines"] for span in line["spans"]]
    counts = Counter()
    for span in spans:
        counts[(span["font"], round(span["size"], 1), span["color"])] += len(span["text"])
    return counts.most_common(1)[0][0], spans


def identify(block):
    if block["type"] != 0 or not block["lines"]:
        return None
    box = fitz.Rect(block["bbox"])
    if box.y0 < 65 or box.y1 > 789:
        return None
    text = text_of(block)
    (font, size, color), spans = typography(block)
    if re.fullmatch(r"(?:Chapter \d+|Appendix [A-C])", text):
        return "number", text
    if font.startswith("LMRoman12-Bold") and color == HEADING_COLOR and box.x0 < 112:
        if size > 16:
            return "chapter", text
        if size >= 11.8 and SECTION.match(text):
            return "section", text
    if CAPTION.match(text) and 9.5 <= size <= 10.3:
        return "caption", text
    if (
        font.startswith("LMRoman")
        and 10.5 <= size <= 11.3
        and color == BODY_COLOR
        and box.x0 < 119
        and not any("Math" in span["font"] for span in spans)
    ):
        return "paragraph", text
    return None


class Exporter:
    def __init__(self, source):
        self.source = source
        self.assets = []
        self.files = []
        self.current = None
        self.buffer = []
        self.captions = Counter()
        self.paragraph_count = 0
        self.pending_chapter = None

    def save_chapter(self):
        if self.current is not None:
            file = CHAPTERS / self.current
            file.write_text("\n\n".join(self.buffer) + "\n", encoding="utf-8")
            self.files.append(f"chapters/{self.current}")
        self.buffer = []

    def chapter(self, number, title):
        self.save_chapter()
        safe = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:55]
        self.current = f"{len(self.files) + 1:02d}-{safe}.tex"
        if number == "Bibliography":
            self.buffer.append(
                r"\chapter*{Bibliography}" + "\n" + r"\addcontentsline{toc}{chapter}{Bibliography}"
            )
        elif number == "Appendix A":
            self.buffer.append(r"\appendix" + "\n" + r"\chapter{" + escape(title) + "}")
        else:
            self.buffer.append(r"\chapter{" + escape(title) + "}")

    def clip(self, page, page_index, top, bottom):
        if bottom - top < 3:
            return None
        bounds = fitz.Rect(58, max(top, 65), 537, min(bottom, 786))
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), clip=bounds, alpha=False)
        pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        ink = np.any(pixels < 245, axis=2)
        yy, xx = np.where(ink)
        if len(xx) < 12:
            return None
        scale = 1.5
        rect = fitz.Rect(
            max(bounds.x0, bounds.x0 + xx.min() / scale - 2),
            max(bounds.y0, bounds.y0 + yy.min() / scale - 2),
            min(bounds.x1, bounds.x0 + (xx.max() + 1) / scale + 2),
            min(bounds.y1, bounds.y0 + (yy.max() + 1) / scale + 2),
        )
        name = f"reference-p{page_index + 1:02d}-{len(self.assets) + 1:03d}.pdf"
        doc = fitz.open()
        new = doc.new_page(width=rect.width, height=rect.height)
        new.show_pdf_page(new.rect, self.source, page_index, clip=rect)
        doc.save(ASSETS / name, garbage=4, deflate=True)
        doc.close()
        self.assets.append(
            {
                "file": f"assets/{name}",
                "physical_page": page_index + 1,
                "printed_page": page.get_label(),
                "clip": list(rect),
            }
        )
        width = min(rect.width, 459.2)
        return (
            r"\begin{center}"
            + "\n"
            + rf"\includegraphics[width={width:.2f}bp,height=.84\textheight,keepaspectratio]{{assets/{name}}}"
            + "\n"
            + r"\end{center}"
        )

    def add(self, kind, value):
        if kind == "number":
            self.pending_chapter = value
        elif kind == "chapter":
            number = self.pending_chapter or value
            self.chapter(number, value)
            self.pending_chapter = None
        elif kind == "section":
            number, title = SECTION.match(value).groups()
            depth = number.count(".")
            command = "section" if depth == 1 else "subsection" if depth == 2 else "subsubsection"
            self.buffer.append(f"\\{command}{{{escape(title)}}}")
        elif kind == "caption":
            category, number, text = CAPTION.match(value).groups()
            self.captions[category.lower()] += 1
            self.buffer.append(rf"\referencecaption{{{category}}}{{{number}}}{{{escape(text)}}}")
        elif kind == "paragraph":
            self.paragraph_count += 1
            self.buffer.append(escape(value))

    def write_page(self, page_index):
        page = self.source[page_index]
        blocks = page.get_text("dict", sort=True)["blocks"]
        candidates = [
            (fitz.Rect(block["bbox"]), result)
            for block in blocks
            if (result := identify(block)) is not None
        ]
        candidates.sort(key=lambda item: item[0].y0)
        selected = []
        for rect, result in candidates:
            if selected and rect.y0 < selected[-1][0].y1 - 0.5:
                continue
            selected.append((rect, result))
        cursor = 65.0
        for rect, (kind, text) in selected:
            # Do not add a graphic before the current chapter's heading.
            graphic = self.clip(page, page_index, cursor, rect.y0 - 0.8)
            if graphic and self.current is not None:
                self.buffer.append(graphic)
            self.add(kind, text)
            cursor = max(cursor, rect.y1 + 0.6)
        graphic = self.clip(page, page_index, cursor, 786.0)
        if graphic and self.current is not None:
            self.buffer.append(graphic)

    def bibliography(self, page_index):
        self.chapter("Bibliography", "Bibliography")
        self.buffer.append(
            r"\begin{enumerate}" + "\n" + r"\renewcommand{\labelenumi}{[\arabic{enumi}]}"
        )
        for block in self.source[page_index].get_text("dict", sort=True)["blocks"]:
            if block["type"] != 0:
                continue
            text = text_of(block)
            match = re.match(r"^\[(\d+)\]\s+(.+)", text)
            if match:
                self.buffer.append(r"\item " + escape(match[2]))
        self.buffer.append(r"\end{enumerate}")

    def cover(self):
        cover = fitz.open()
        page = cover.new_page(width=self.source[0].rect.width, height=self.source[0].rect.height)
        page.show_pdf_page(page.rect, self.source, 0)
        cover.save(ASSETS / "cover.pdf", deflate=True)
        cover.close()


def revised_text():
    tex = (REPORT / "summary_conclusion.tex").read_text(encoding="utf-8")
    body = tex.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    abstract, conclusion = body.split(r"\newgeometry", 1)
    abstract = abstract.replace(r"\color{Body}", "").strip()
    conclusion = conclusion.split("\n", 1)[1].strip()
    return abstract, conclusion


def appendix(letter, filename, title):
    text = (REPORT / filename).read_text(encoding="utf-8")
    body = text[text.index(r"\section{") :]
    # The appendix-local lists are superseded by the unified lists in main.tex.
    body = body.split(r"\section{Supplementary figures and tables}")[0].rstrip()
    body = body.removesuffix(r"\clearpage").rstrip()
    pattern = re.compile(r"(\\includegraphics\[[^\n]*\])\{([^{}]+)\}")

    def copy_asset(match):
        file = ROOT / match[2]
        name = f"appendix-{letter.lower()}-{file.name}"
        shutil.copyfile(file, ASSETS / name)
        return f"{match[1]}{{assets/{name}}}"

    body = pattern.sub(copy_asset, body)
    body = r"\chapter{" + title + "}\n\n" + body + "\n"
    path = CHAPTERS / f"appendix-{letter.lower()}.tex"
    path.write_text(body, encoding="utf-8")
    return f"chapters/{path.name}"


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Choose an empty LaTeX output folder: {OUTPUT}")
    ASSETS.mkdir(parents=True)
    CHAPTERS.mkdir()
    abstract, conclusion = revised_text()
    with fitz.open(REPORT / "final_report_extended.pdf") as pdf:
        exporter = Exporter(pdf)
        exporter.cover()
        for index in range(7, 65):
            if index == 54:
                exporter.chapter("Chapter 15", "General Conclusion")
                exporter.buffer.append(conclusion)
            elif index == 55:
                exporter.bibliography(index)
            else:
                exporter.write_page(index)
        exporter.save_chapter()
        # Retain the original abbreviations table as a vector asset.
        table = exporter.clip(pdf[6], 6, 131, 770)
        (CHAPTERS / "abbreviations.tex").write_text(table + "\n", encoding="utf-8")
    (CHAPTERS / "abstract.tex").write_text(abstract + "\n", encoding="utf-8")
    files = exporter.files + [
        appendix("D", "peer_extension.tex", "Additional experiments and methodological extensions"),
        appendix(
            "E",
            "peer_protocol_appendix.tex",
            "Reconstructed protocol and independent sensitivity analysis",
        ),
    ]
    preamble = (
        (REPORT / "peer_extension.tex").read_text(encoding="utf-8").split(r"\begin{document}", 1)[0]
    )
    preamble = preamble.replace("The Tumor Paradox - Appendix D", "The Tumor Paradox")
    preamble = preamble.replace(
        r"\usepackage{hyperref}", r"\usepackage{amsmath}" + "\n" + r"\usepackage{hyperref}"
    )
    preamble = preamble.replace(
        r"\titleformat{\section}",
        r"\titleformat{\chapter}[display]{\normalfont\bfseries\color{Heading}}{\large\color{Accent}\chaptertitlename\ \thechapter}{4pt}{\LARGE}"
        + "\n"
        + r"\titlespacing*{\chapter}{0pt}{20pt}{14pt}"
        + "\n"
        + r"\titleformat{\section}",
    )
    main_tex = (
        preamble
        + r"""
% Original captions use the published labels, even when the manuscript reflows.
\newcommand{\referencecaption}[3]{%
  \phantomsection
  \par\smallskip\noindent{\small\textbf{#1 #2:} #3\par}%
  \def\refkind{#1}\def\refkindfigure{Figure}%
  \ifx\refkind\refkindfigure
    \addcontentsline{lof}{figure}{\protect\numberline{#2}#3}%
  \else
    \addcontentsline{lot}{table}{\protect\numberline{#2}#3}%
  \fi\smallskip
}
\begin{document}
\color{Body}
\thispagestyle{empty}
\AddToHookNext{shipout/background}{\put(0,-\paperheight){\includegraphics[width=\paperwidth,height=\paperheight]{assets/cover.pdf}}}
\null
\clearpage
\pagenumbering{roman}
\chapter*{Abstract}
\addcontentsline{toc}{chapter}{Abstract}
\input{chapters/abstract}
\tableofcontents
\listoffigures
\listoftables
\chapter*{Abbreviations}
\addcontentsline{toc}{chapter}{Abbreviations}
\input{chapters/abbreviations}
\clearpage
\pagenumbering{arabic}
"""
    )
    main_tex += "\n".join(
        r"\input{" + str(Path(file).with_suffix("")).replace("\\", "/") + "}" for file in files
    )
    main_tex += "\n\\end{document}\n"
    (OUTPUT / "main.tex").write_text(main_tex, encoding="utf-8")
    audit = {
        "source": "final_report_extended.pdf",
        "chapters": files,
        "editable_paragraphs": exporter.paragraph_count,
        "original_captions": dict(exporter.captions),
        "preserved_visual_regions": exporter.assets,
    }
    (OUTPUT / "reference_assets.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Recovered {exporter.paragraph_count} original prose blocks and {len(exporter.assets)} vector regions."
    )
    print(f"Original captions: {dict(exporter.captions)}; chapter sources: {len(files)}.")


if __name__ == "__main__":
    main()
