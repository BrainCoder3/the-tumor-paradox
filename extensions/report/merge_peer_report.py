"""Append the supplementary study to the original PDF and update its indexes."""

import argparse
import tempfile
from pathlib import Path

import fitz
from pypdf import PdfWriter


ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm"
LEFT, RIGHT = 68.03, 527.25
SIZE = 9.96
NAVY = (20 / 255, 39 / 255, 61 / 255)
BODY = (34 / 255, 45 / 255, 54 / 255)


def add_index(document, original_pages, appendix_toc):
    regular_file = FONT_DIR / "lmroman10-regular.otf"
    bold_file = FONT_DIR / "lmroman10-bold.otf"
    regular, bold = (fitz.Font(fontfile=str(path)) for path in (regular_file, bold_file))

    def line(page, label, title, number, baseline, target, heading=False):
        page.insert_font(fontname="SuppRegular", fontfile=str(regular_file))
        page.insert_font(fontname="SuppBold", fontfile=str(bold_file))
        font, name = (bold, "SuppBold") if heading else (regular, "SuppRegular")
        start, text_x = (LEFT, LEFT + 15) if heading else (LEFT + 15, LEFT + 45)
        page.insert_text((start, baseline), label, fontsize=SIZE, fontname=name, color=NAVY)
        page.insert_text(
            (text_x, baseline), title, fontsize=SIZE, fontname=name, color=NAVY if heading else BODY
        )
        num = str(number)
        num_x = RIGHT - font.text_length(num, fontsize=SIZE)
        if not heading:
            title_end = text_x + regular.text_length(title, fontsize=SIZE)
            dot_step = regular.text_length(".  ", fontsize=SIZE)
            gap = num_x - title_end - 14
            if gap > dot_step:
                dots = ".  " * int(gap / dot_step)
                page.insert_text(
                    (title_end + 7, baseline), dots, fontsize=SIZE, fontname=name, color=BODY
                )
        page.insert_text((num_x, baseline), num, fontsize=SIZE, fontname=name, color=BODY)
        page.insert_link(
            {
                "kind": fitz.LINK_GOTO,
                "from": fitz.Rect(start, baseline - 9, RIGHT + 1, baseline + 3),
                "page": target,
                "to": fitz.Point(0, 0),
            }
        )

    contents = document[3]
    line(
        contents,
        "D",
        "Additional experiments and methodological extensions",
        59,
        564.1,
        original_pages,
        True,
    )
    sections = [(title, number) for level, title, number in appendix_toc if level == 2]
    for i, (title, local_page) in enumerate(sections, start=1):
        line(
            contents,
            f"D.{i}",
            title,
            58 + local_page,
            564.1 + 11.96 * i,
            original_pages + local_page - 1,
        )

    index_page = next(
        number for title, number in sections if title == "Supplementary figures and tables"
    )
    line(
        document[4],
        "D",
        "Additional figures D.1-D.8 (supplementary index)",
        58 + index_page,
        775.0,
        original_pages + index_page - 1,
    )
    line(
        document[5],
        "D",
        "Additional tables D.1-D.11 (supplementary index)",
        58 + index_page,
        679.0,
        original_pages + index_page - 1,
    )


def verify(original, combined, appendix_count):
    assert combined.page_count == original.page_count + appendix_count
    assert combined.get_page_labels() == original.get_page_labels()
    for i, page in enumerate(original):
        counterpart = combined[i]
        assert page.get_label() == counterpart.get_label()
        if i in (3, 4, 5):
            # New index entries are below all pre-existing content on these three pages.
            top = (550, 762, 664)[i - 3]
            for clip in (
                fitz.Rect(0, 0, page.rect.width, top),
                fitz.Rect(0, 792, page.rect.width, page.rect.height),
            ):
                assert (
                    page.get_pixmap(matrix=fitz.Matrix(0.65, 0.65), clip=clip).samples
                    == counterpart.get_pixmap(matrix=fitz.Matrix(0.65, 0.65), clip=clip).samples
                )
        else:
            assert page.get_text() == counterpart.get_text()
            assert (
                page.get_pixmap(matrix=fitz.Matrix(0.55, 0.55)).samples
                == counterpart.get_pixmap(matrix=fitz.Matrix(0.55, 0.55)).samples
            ), f"Original page {i + 1} changed visually."
        assert len(counterpart.get_links()) >= len(page.get_links())
    assert combined.get_toc()[: len(original.get_toc())] == original.get_toc()
    assert combined[original.page_count].get_label() == "59"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path.home() / "Downloads/final_report.pdf")
    parser.add_argument(
        "--appendix", type=Path, default=ROOT / ".venv/report-build/peer_extension.pdf"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "report/final_report_extended.pdf")
    args = parser.parse_args()
    if args.original.resolve() == args.output.resolve():
        raise ValueError("The original reference PDF must remain intact.")

    with fitz.open(args.original) as original, fitz.open(args.appendix) as appendix:
        assert original.page_count == 65 and original[-1].get_label() == "58"
        with tempfile.TemporaryDirectory(dir=ROOT / ".venv/report-build") as scratch:
            intermediate = Path(scratch) / "merged.pdf"
            writer = PdfWriter(clone_from=str(args.original))
            writer.append(str(args.appendix), import_outline=True)
            with intermediate.open("wb") as stream:
                writer.write(stream)
            with fitz.open(intermediate) as combined:
                combined.set_page_labels(original.get_page_labels())
                add_index(combined, original.page_count, appendix.get_toc())
                # Preserve page streams and names; clean only unused temporary objects.
                combined.save(args.output, garbage=0)
        with fitz.open(args.output) as final:
            verify(original, final, appendix.page_count)
            print(
                f"Verified {original.page_count} reference pages and {appendix.page_count} appended pages: {final.page_count} total."
            )


if __name__ == "__main__":
    main()
