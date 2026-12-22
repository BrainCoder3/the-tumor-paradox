"""Build the English PDF from REPORT.md without running a LaTeX engine."""

import argparse
from html import escape
from pathlib import Path
import re

import mistune
import yaml
from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


REPORT = Path(__file__).resolve().parent
OUTPUT = REPORT.parent / ".venv/report-build/formal_report.pdf"
NAVY = "#183952"
TEAL = "#08796E"
SLATE = "#4F6271"
INK = "#263038"
FAINT = "#D6E2E9"
PALE = "#F0F5F7"
MARGIN = 24 * mm
WIDTH = A4[0] - 2 * MARGIN
ASCII_DASHES = str.maketrans({character: "-" for character in "‐‑‒–—"})
COMPACT_CHAPTERS = {"2", "3", "7", "8", "11", "12", "13"}
DENSE_CHAPTERS = {"2", "12"}
ENDING_SECTION_GROUPS = {"8": 3, "10": 5}
DEFAULT_KEYWORDS = (
    "Brain MRI, patient-level evaluation, convolutional neural networks, tumor crops, "
    "Grad-CAM, controlled occlusion, transfer learning"
)
FALLBACK_TABLE_CAPTIONS = {
    "Partition": "Patient and slice counts by partition",
    "Stage": "Architecture of the custom convolutional classifier",
    "Input view in the notebook": "One-epoch results from the exploratory notebook",
    "Input or reference": "Custom CNN classification results on held-out patients",
    "Slices in group": "Patient-weighted Grad-CAM overlap by slice-level correctness",
    "Input": "Held-out patient results for the MobileNetV3 Small extension",
    "File or directory": "Reproduction files and their contents",
    "Item": "Model card for the brain tumor classification study",
}


def register_fonts():
    fonts = Path("C:/Windows/Fonts")
    faces = {
        "Body": ("georgia.ttf", "DejaVuSerif.ttf"),
        "BodyBold": ("georgiab.ttf", "DejaVuSerif-Bold.ttf"),
        "BodyItalic": ("georgiai.ttf", "DejaVuSerif-Italic.ttf"),
        "BodyBoldItalic": ("georgiaz.ttf", "DejaVuSerif-BoldItalic.ttf"),
        "Sans": ("arial.ttf", "DejaVuSans.ttf"),
        "SansBold": ("arialbd.ttf", "DejaVuSans-Bold.ttf"),
        "Mono": ("consola.ttf", "DejaVuSansMono.ttf"),
    }
    for name, (windows_file, fallback) in faces.items():
        font_file = fonts / windows_file
        if not font_file.is_file():
            from matplotlib import get_data_path

            font_file = Path(get_data_path()) / "fonts/ttf" / fallback
        pdfmetrics.registerFont(TTFont(name, str(font_file)))
    pdfmetrics.registerFontFamily(
        "Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBoldItalic"
    )
    pdfmetrics.registerFontFamily(
        "Sans", normal="Sans", bold="SansBold", italic="Sans", boldItalic="SansBold"
    )


def styles():
    body = ParagraphStyle(
        "Body",
        fontName="Body",
        fontSize=10.2,
        leading=14.35,
        textColor=INK,
        spaceAfter=7,
        allowOrphans=0,
        allowWidows=0,
    )
    heading = ParagraphStyle(
        "Section",
        parent=body,
        fontName="SansBold",
        fontSize=16.8,
        leading=20.4,
        textColor=NAVY,
        spaceBefore=16,
        spaceAfter=8,
        keepWithNext=True,
    )
    subheading = ParagraphStyle(
        "Subsection", parent=heading, fontSize=12, leading=15, spaceBefore=10, spaceAfter=5
    )
    table = ParagraphStyle(
        "Table",
        parent=body,
        fontName="Sans",
        fontSize=8.7,
        leading=11.4,
        spaceAfter=0,
        allowOrphans=1,
        allowWidows=1,
    )
    tab_head = ParagraphStyle("TableHeader", parent=table, fontName="SansBold", textColor="white")
    return {
        "body": body,
        "compact_body": ParagraphStyle("CompactBody", parent=body, leading=13.4, spaceAfter=5.5),
        "dense_body": ParagraphStyle("DenseBody", parent=body, leading=12.65, spaceAfter=5),
        "h2": heading,
        "h3": subheading,
        "table": table,
        "table_header": tab_head,
        "compact_h3": ParagraphStyle(
            "CompactSubsection", parent=subheading, leading=14.2, spaceBefore=8, spaceAfter=4
        ),
        "numeric": ParagraphStyle("Number", parent=table, alignment=TA_RIGHT),
        "numeric_header": ParagraphStyle("NumberHeader", parent=tab_head, alignment=TA_RIGHT),
        "chapter": ParagraphStyle(
            "Chapter",
            parent=heading,
            fontName="BodyBold",
            fontSize=21.5,
            leading=26,
            spaceBefore=0,
            spaceAfter=11,
        ),
        "chapter_label": ParagraphStyle(
            "ChapterLabel",
            parent=body,
            fontName="SansBold",
            fontSize=10,
            leading=14,
            textColor=TEAL,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "front_title": ParagraphStyle(
            "FrontTitle",
            parent=heading,
            fontName="BodyBold",
            fontSize=22,
            leading=27,
            spaceBefore=0,
            spaceAfter=15,
        ),
        "toc": ParagraphStyle(
            "Contents",
            parent=body,
            fontName="SansBold",
            fontSize=10.0,
            leading=14,
            spaceBefore=4,
            spaceAfter=1,
            textColor=NAVY,
            rightIndent=20,
        ),
        "toc_sub": ParagraphStyle(
            "ContentsSub",
            parent=body,
            fontName="Sans",
            fontSize=9.1,
            leading=13,
            leftIndent=15,
            spaceAfter=0,
            textColor=SLATE,
            rightIndent=20,
        ),
        "list_index": ParagraphStyle(
            "ListIndex",
            parent=body,
            fontName="Sans",
            fontSize=10,
            leading=13,
            spaceBefore=1.8,
            spaceAfter=0,
            textColor=NAVY,
            rightIndent=20,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=body,
            fontName="Sans",
            fontSize=8.9,
            leading=12,
            textColor=SLATE,
            spaceBefore=5,
            spaceAfter=3,
        ),
        "table_caption": ParagraphStyle(
            "TableCaption",
            parent=body,
            fontName="Sans",
            fontSize=9.1,
            leading=12,
            textColor=NAVY,
            spaceBefore=6,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "reference": ParagraphStyle(
            "Reference",
            parent=body,
            leftIndent=18,
            firstLineIndent=-18,
            fontSize=9.65,
            leading=13.8,
            spaceAfter=7,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=body,
            fontName="Mono",
            fontSize=8,
            leading=12,
            leftIndent=9,
            rightIndent=9,
            spaceBefore=7,
            spaceAfter=9,
            borderColor=FAINT,
            borderWidth=0.45,
            borderPadding=8,
            backColor=PALE,
        ),
    }


def read_source(source):
    text = source.read_text(encoding="utf-8-sig")
    metadata, body = re.match(r"\A---\s*\n(.*?)^---\s*\n(.*)\Z", text, re.S | re.M).groups()
    body = re.sub(r"^\\clearpage[ \t]*$", "", body, flags=re.M)
    body = re.sub(r"(\)\{width=\d+%\})$", ")", body, flags=re.M)
    body = re.sub(r"[ \t]+\{\.unnumbered\}$", "", body, flags=re.M)
    body = re.sub(r"(?<!\[)\[(\d+)\](?![\[(])", r"[\1](#reference-\1)", body)
    parse = mistune.create_markdown(renderer="ast", plugins=["table", "math"])
    return yaml.safe_load(metadata), parse(body)


def math_markup(raw):
    text = raw.replace(r"\mathrm{ReLU}", "ReLU").replace(r"\sum", "∑").replace(r"\alpha", "α")
    text = text.replace(r"\exp", "exp").replace(r"\log", "log")
    text = escape(text)
    text = re.sub(r"_([A-Za-z])", r"<sub>\1</sub>", text)
    return re.sub(r"\^([A-Za-z])", r"<super>\1</super>", text)


def inline(nodes):
    rendered = []
    for node in nodes:
        kind = node["type"]
        children = node.get("children", [])
        raw = node.get("raw", "").translate(ASCII_DASHES)
        if kind == "text":
            rendered.append(escape(raw))
        elif kind == "strong":
            rendered.append(f"<b>{inline(children)}</b>")
        elif kind == "emphasis":
            rendered.append(f"<i>{inline(children)}</i>")
        elif kind == "codespan":
            rendered.append(f'<font name="Mono">{escape(raw)}</font>')
        elif kind == "link":
            url = escape(node["attrs"]["url"], quote=True)
            label = f"[{inline(children)}]" if url.startswith("#reference-") else inline(children)
            rendered.append(f'<link href="{url}" color="{TEAL}">{label}</link>')
        elif kind == "inline_math":
            rendered.append(math_markup(raw))
        elif kind in {"softbreak", "linebreak"}:
            rendered.append("<br/>" if kind == "linebreak" else " ")
        else:
            raise ValueError(f"Unsupported inline Markdown node {kind!r}")
    return "".join(rendered)


def plain(nodes):
    return "".join(node.get("raw", "") + plain(node.get("children", [])) for node in nodes)


def render_table(token, typography):
    head, body = token["children"]
    rows = [head["children"], *[row["children"] for row in body["children"]]]
    size = [max(len(plain(cell["children"])) for cell in column) for column in zip(*rows)]
    weights = [max(3.0, value**0.61) for value in size]
    if len(weights) == 2:
        first_share = 0.38 if size[0] > 31 else 0.28
        widths = [WIDTH * first_share, WIDTH * (1 - first_share)]
    else:
        # Preserve each heading word, then share the remaining space by content size.
        minimums = [
            15
            + max(
                pdfmetrics.stringWidth(word, "SansBold", 8.7)
                for word in plain(cell["children"]).split()
            )
            for cell in rows[0]
        ]
        spare = WIDTH - sum(minimums)
        widths = [
            minimum + spare * weight / sum(weights) for minimum, weight in zip(minimums, weights)
        ]
    paragraphs = []
    for number, row in enumerate(rows):
        cells = []
        for cell in row:
            right = cell["attrs"]["align"] == "right"
            style = (
                ("numeric_header" if right else "table_header")
                if number == 0
                else ("numeric" if right else "table")
            )
            cells.append(Paragraph(inline(cell["children"]), typography[style]))
        paragraphs.append(cells)
    table = Table(
        paragraphs, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceBefore=4, spaceAfter=10
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), (colors.white, colors.HexColor(PALE))),
                ("LINEBELOW", (0, -1), (-1, -1), 0.55, colors.HexColor(FAINT)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def index_caption(kind, number, text, markup, style):
    caption = Paragraph(f"<b>{kind} {number}.</b> {markup}", style)
    caption.list_info = (
        f"{kind}Entry",
        f"{number}  {short_caption(text)}",
        f"{kind.lower()}-{number}",
    )
    return caption


def short_caption(text):
    """Use the leading phrase for a running list, retaining the full caption beside the figure."""
    first = re.split(r"(?<=[.?!])\s+", text, maxsplit=1)[0].rstrip(".")
    return first if len(first) <= 100 else first[:99].rsplit(" ", 1)[0] + "…"


def render_figure(token, source, figure_number, typography):
    attachment = source.parent / token["attrs"]["url"]
    with PillowImage.open(attachment) as pixels:
        width, height = pixels.size
    image_scale = {
        "project_roadmap.png": 0.86,
        "occlusion_patient_retention.png": 0.90,
        "occlusion_paired_differences.png": 0.90,
        "cam_target_comparison.png": 0.90,
    }
    image_width = WIDTH * image_scale.get(attachment.name.removeprefix("appendix-d-"), 1)
    figure = Image(
        str(attachment), width=image_width, height=image_width * height / width, hAlign="CENTER"
    )
    caption = index_caption(
        "Figure",
        figure_number,
        plain(token["children"]),
        inline(token["children"]),
        typography["caption"],
    )
    return KeepTogether([Spacer(1, 5), figure, caption, Spacer(1, 7)])


def header_name(title, fallback_number):
    chapter = re.match(r"^Chapter\s+(\d+)[.\-:–—\s]+(.+)$", title, re.I)
    appendix = re.match(r"^Appendix\s+([A-Z])[.\-:–—\s]+(.+)$", title, re.I)
    if chapter:
        number, title = chapter.groups()
        return f"Chapter {number}", number, title
    if appendix:
        number, title = appendix.groups()
        return f"Appendix {number}", number, title
    if title == "References":
        return "", "", title
    number = str(fallback_number)
    return f"Chapter {number}", number, title


TABLE_PREFIX = re.compile(r"^Table(?:\s+[A-Z\d][A-Z\d.\-]*)?\s*[:.]\s*", re.I)


def table_caption(nodes):
    text = plain(nodes)
    if not TABLE_PREFIX.match(text):
        return None
    markup = re.sub(
        r"^(?:<b>)?" + TABLE_PREFIX.pattern[1:] + r"(?:</b>)?\s*",
        "",
        inline(nodes),
        count=1,
        flags=re.I,
    )
    return TABLE_PREFIX.sub("", text, count=1), markup


def render_body(nodes, source, typography):
    story = []
    chapter = 0
    prefix = ""
    section_number = 0
    subsection_number = 0
    figure_number = 0
    table_number = 0
    queued_caption = None
    body_style = typography["body"]
    subsection_style = typography["h3"]
    ending_group_start = None
    nodes = [token for token in nodes if token["type"] != "blank_line"]
    for position, token in enumerate(nodes):
        kind = token["type"]
        children = token.get("children", [])
        if kind == "heading":
            level = token["attrs"]["level"]
            original_title = plain(children)
            if level <= 2:
                if ending_group_start is not None:
                    story[ending_group_start:] = [KeepTogether(story[ending_group_start:])]
                    ending_group_start = None
                if story:
                    story.append(PageBreak())
                label, prefix, title = header_name(original_title, chapter + 1)
                if prefix.isdigit():
                    chapter = int(prefix)
                is_compact = prefix in COMPACT_CHAPTERS
                body_style = typography[
                    "dense_body"
                    if prefix in DENSE_CHAPTERS
                    else "compact_body"
                    if is_compact
                    else "body"
                ]
                subsection_style = typography["compact_h3" if is_compact else "h3"]
                section_number = subsection_number = figure_number = table_number = 0
                flow_label = (
                    Paragraph(escape(label), typography["chapter_label"]) if label else None
                )
                if flow_label:
                    story.append(flow_label)
                heading = Paragraph(escape(title), typography["chapter"])
                index_title = f"{label}  {title}" if label else title
                heading.chapter_title = title
            else:
                title = re.sub(r"^(?:[A-Z]|\d+)(?:\.\d+)+\.?\s+", "", original_title)
                if level == 3:
                    section_number += 1
                    subsection_number = 0
                    number = f"{prefix}.{section_number}"
                else:
                    subsection_number += 1
                    number = f"{prefix}.{section_number}.{subsection_number}"
                index_title = f"{number}  {title}" if prefix else title
                heading = Paragraph(escape(index_title), subsection_style)
                if level == 3 and ENDING_SECTION_GROUPS.get(prefix) == section_number:
                    ending_group_start = len(story)
            heading.outline_info = (max(0, level - 2), index_title, f"heading-{position}")
            story.append(heading)
        elif kind == "paragraph":
            if len(children) == 1 and children[0]["type"] == "image":
                if Path(children[0]["attrs"]["url"]).name.removeprefix("appendix-d-") == "cam_target_comparison.png":
                    ending_group_start = len(story)
                figure_number += 1
                story.append(
                    render_figure(children[0], source, f"{prefix}.{figure_number}", typography)
                )
            elif (
                position + 1 < len(nodes)
                and nodes[position + 1]["type"] == "table"
                and table_caption(children)
            ):
                queued_caption = table_caption(children)
            else:
                story.append(Paragraph(inline(children), body_style))
        elif kind == "table":
            table_number += 1
            table = render_table(token, typography)
            first_column = plain(children[0]["children"][0]["children"])
            title = FALLBACK_TABLE_CAPTIONS.get(first_column, first_column)
            caption_text, caption_markup = queued_caption or (title, escape(title))
            queued_caption = None
            caption = index_caption(
                "Table",
                f"{prefix}.{table_number}",
                caption_text,
                caption_markup,
                typography["table_caption"],
            )
            heading = []
            while story and (
                hasattr(story[-1], "outline_info")
                or isinstance(story[-1], Paragraph)
                and story[-1].style is typography["chapter_label"]
            ):
                heading.insert(0, story.pop())
            if len(children[1]["children"]) <= 5:
                story.append(KeepTogether([*heading, caption, table]))
            else:
                story.extend([*heading, caption, table])
        elif kind == "block_code":
            story.append(Preformatted(token["raw"].rstrip(), typography["code"], maxLineLength=105))
        elif kind == "list" and token["attrs"]["ordered"]:
            for index, item in enumerate(children, start=token["attrs"].get("start", 1)):
                for position, block in enumerate(item["children"]):
                    markup = inline(block["children"])
                    if position == 0:
                        markup = f'<a name="reference-{index}"/>{index}.&nbsp;&nbsp;{markup}'
                    story.append(Paragraph(markup, typography["reference"]))
        else:
            raise ValueError(f"Unsupported block Markdown node {kind!r}")
    if ending_group_start is not None:
        story[ending_group_start:] = [KeepTogether(story[ending_group_start:])]
    return story


class ReportDocument(BaseDocTemplate):
    body_first_page = None

    def beforeDocument(self):
        self.previous_body_first_page = self.body_first_page
        self.body_first_page = None
        self.chapter_title = ""
        self.chapter_opening_page = 0

    def folio(self, page):
        start = self.body_first_page or self.previous_body_first_page or 7
        return str(page - start + 1) if page >= start else roman(max(0, page - 1))

    def afterFlowable(self, flowable):
        if hasattr(flowable, "chapter_title"):
            self.chapter_title = flowable.chapter_title
            self.chapter_opening_page = self.page
        if hasattr(flowable, "outline_info"):
            level, title, key = flowable.outline_info
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level=level, closed=True)
            if not getattr(flowable, "skip_contents", False):
                self.notify("TOCEntry", (min(level, 1), escape(title), self.page, key))
        if hasattr(flowable, "list_info"):
            event, title, key = flowable.list_info
            self.canv.bookmarkPage(key)
            self.notify(event, (0, escape(title), self.page, key))


class ReportIndex(TableOfContents):
    def __init__(self, event, levels, formatter):
        super().__init__()
        self.event = event
        self.levelStyles = levels
        self.formatter = formatter
        self.dotsMinLevel = 0
        padding = 1.0 if event == "TableEntry" else 1.45
        self.tableStyle.add("TOPPADDING", (0, 0), (-1, -1), padding)
        self.tableStyle.add("BOTTOMPADDING", (0, 0), (-1, -1), padding)

    def notify(self, kind, data):
        if kind == self.event:
            self.addEntry(*data)


def roman(value):
    result = []
    for amount, glyph in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        count, value = divmod(value, amount)
        result.append(glyph * count)
    return "".join(result)


def cover(canvas, document):
    width, height = document.pagesize
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(FAINT))
    canvas.setLineWidth(0.75)
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.rect(0, height - 9 * mm, width, 9 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.rect(0, height - 10.7 * mm, width * 0.27, 1.7 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.setFont("SansBold", 18)
    canvas.drawString(MARGIN, height - 32 * mm, "ENSA Tétouan")
    canvas.setFont("Sans", 10.5)
    canvas.drawString(
        MARGIN, height - 39 * mm, "École Nationale des Sciences Appliquées de Tétouan"
    )
    canvas.line(MARGIN, height - 47 * mm, width - MARGIN, height - 47 * mm)

    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.setFont("SansBold", 11)
    canvas.drawString(MARGIN, height - 65 * mm, "DEEP LEARNING COURSE PROJECT")
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.setFont("BodyBold", 33)
    canvas.drawString(MARGIN, height - 84 * mm, document.metadata["title"])
    canvas.setFont("BodyItalic", 19.5)
    canvas.drawString(MARGIN, height - 96 * mm, document.metadata["subtitle"])
    canvas.line(MARGIN, height - 108 * mm, width - MARGIN, height - 108 * mm)

    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.setFont("BodyBold", 12.8)
    canvas.drawString(MARGIN, 137 * mm, "Brain tumor classification")
    canvas.setFont("Sans", 10)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawString(MARGIN, 128.5 * mm, "Whole MRI slices, expert-guided crops,")
    canvas.drawString(MARGIN, 123 * mm, "and visualization of model decisions")
    if document.cover_image:
        side = 67 * mm
        x = width - MARGIN - side
        canvas.setFillColor(colors.HexColor(TEAL))
        canvas.rect(x, 84 * mm + side, side, 1.0 * mm, fill=1, stroke=0)
        canvas.drawImage(document.cover_image, x, 84 * mm, width=side, height=side)
        canvas.setFont("Sans", 8.5)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.drawRightString(
            width - MARGIN, 78.5 * mm, "Prepared contrast-enhanced MRI with tumor contour"
        )
    canvas.line(MARGIN, 58 * mm, width - MARGIN, 58 * mm)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.setFont("SansBold", 9)
    canvas.drawString(MARGIN, 49 * mm, "ACADEMIC YEAR")
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.setFont("SansBold", 13)
    canvas.drawString(MARGIN, 41 * mm, str(document.metadata.get("academic-year", "2026-2027")))
    canvas.setFont("Sans", 10)
    canvas.drawRightString(width - MARGIN, 41 * mm, str(document.metadata["date"]))
    canvas.addPageLabel(0, prefix="Cover")
    canvas.restoreState()


def front_marks(canvas, document):
    if document.page == 2:
        canvas.addPageLabel(1, style="ROMAN_LOWER", start=1)
    draw_folio(canvas, document, False)


def body_marks(canvas, document):
    if document.body_first_page is None:
        document.body_first_page = document.page
        canvas.addPageLabel(document.page - 1, style="ARABIC", start=1)
    draw_folio(canvas, document, True)


def draw_folio(canvas, document, body):
    width, height = document.pagesize
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(FAINT))
    canvas.setLineWidth(0.55)
    if body and document.chapter_opening_page != document.page:
        canvas.line(MARGIN, height - 17.5 * mm, width - MARGIN, height - 17.5 * mm)
        canvas.setFont("SansBold", 8)
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.drawString(MARGIN, height - 14.5 * mm, "BEYOND THE DIAGNOSIS")
        canvas.setFont("Sans", 8)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.drawRightString(width - MARGIN, height - 14.5 * mm, document.chapter_title)
    canvas.setFont("Sans", 8.5)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawRightString(width - MARGIN, 13.3 * mm, document.folio(document.page))
    canvas.restoreState()


def cover_thumbnail(source):
    image_file = source.parent / "figures/data_example.png"
    if not image_file.exists():
        return None
    with PillowImage.open(image_file) as image:
        # The middle column in make_figures.py is the prepared slice with its mask contour.
        width, height = image.size
        side = round(width * 0.286)
        left, top = (width - side) // 2, round(height * 0.131)
        return ImageReader(image.crop((left, top, left + side, top + side)).convert("RGB"))


def front_heading(title, typography, skip_contents=False):
    heading = Paragraph(escape(title), typography["front_title"])
    heading.outline_info = (0, title, "front-" + title.lower().replace(" ", "-"))
    heading.skip_contents = skip_contents
    return heading


def separate_abbreviations(nodes):
    marks = [
        index
        for index, token in enumerate(nodes)
        if token["type"] == "heading" and token["attrs"]["level"] <= 2
    ]
    for position, start in enumerate(marks):
        if plain(nodes[start]["children"]).lower() == "abbreviations":
            end = marks[position + 1] if position + 1 < len(marks) else len(nodes)
            return nodes[:start] + nodes[end:], nodes[start + 1 : end]
    return nodes, []


def render(source, output):
    metadata, nodes = read_source(source)
    nodes, abbreviations = separate_abbreviations(nodes)
    register_fonts()
    typography = styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    document = ReportDocument(
        str(output),
        pagesize=A4,
        title=metadata["title"],
        subject=metadata["subtitle"],
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )
    document.metadata = metadata
    document.cover_image = cover_thumbnail(source)
    frame = Frame(
        MARGIN,
        MARGIN,
        WIDTH,
        A4[1] - 2 * MARGIN,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    body_margin = 21 * mm
    body_frame = Frame(
        MARGIN,
        body_margin,
        WIDTH,
        A4[1] - 2 * body_margin,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    document.addPageTemplates(
        [
            PageTemplate(id="Cover", frames=frame, onPage=cover),
            PageTemplate(id="Front", frames=frame, onPageEnd=front_marks),
            PageTemplate(id="Body", frames=body_frame, onPageEnd=body_marks),
        ]
    )
    keywords = metadata.get("keywords", DEFAULT_KEYWORDS)
    if isinstance(keywords, list):
        keywords = ", ".join(keywords)
    front = [
        Spacer(1, 1),
        NextPageTemplate("Front"),
        PageBreak(),
        front_heading("Abstract", typography),
        Paragraph(escape(metadata["abstract"].translate(ASCII_DASHES)), typography["body"]),
        Spacer(1, 8),
        Paragraph(f"<b>Keywords.</b> {escape(keywords)}", typography["body"]),
        PageBreak(),
        front_heading("Contents", typography, skip_contents=True),
        ReportIndex("TOCEntry", [typography["toc"], typography["toc_sub"]], document.folio),
        PageBreak(),
        front_heading("List of Figures", typography),
        ReportIndex("FigureEntry", [typography["list_index"]], document.folio),
        PageBreak(),
        front_heading("List of Tables", typography),
        ReportIndex("TableEntry", [typography["list_index"]], document.folio),
    ]
    if abbreviations:
        front.extend([PageBreak(), front_heading("Abbreviations", typography)])
        for token in abbreviations:
            if token["type"] == "table":
                front.append(render_table(token, typography))
            elif token["type"] == "paragraph":
                front.append(Paragraph(inline(token["children"]), typography["body"]))
    document.multiBuild(
        front + [NextPageTemplate("Body"), PageBreak()] + render_body(nodes, source, typography)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPORT / "REPORT.md")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    render(arguments.source, arguments.output)
