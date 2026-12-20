"""Replace the two requested body texts while keeping the report's pagination."""

import argparse
from copy import deepcopy
from pathlib import Path

import fitz


PAGES = ((1, 128.0, "Abstract", "3,064"), (54, 147.0, "General Conclusion", "97.66%"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replace_bodies(source, replacement, output):
    with fitz.open(source) as report, fitz.open(replacement) as new_text:
        require(len(new_text) == len(PAGES), "Expected an abstract and a conclusion page.")
        original_outline = report.get_toc()
        originals = deepcopy(report.resolve_names())
        labels = report.get_page_labels()

        for index, (number, top, heading, expected) in enumerate(PAGES):
            page = report[number]
            incoming = new_text[index]
            require(heading in page.get_text(), f"Wrong target page: {heading}")
            require(
                abs(page.rect.width - incoming.rect.width) < 0.5
                and abs(page.rect.height - incoming.rect.height) < 0.5,
                "The replacement's page size differs from the reference.",
            )
            blocks = incoming.get_text("blocks")
            require(expected in incoming.get_text() and blocks, f"Missing revised {heading} text.")
            require(
                all(top <= b[1] and b[3] <= 785 for b in blocks),
                f"The {heading} text exceeds its available page area.",
            )
            area = fitz.Rect(65, top, page.rect.width - 65, 786)
            page.add_redact_annot(area, fill=(1, 1, 1), cross_out=False)
            page.apply_redactions(images=0, graphics=0, text=0)
            page.show_pdf_page(page.rect, new_text, index, overlay=True)

        report.save(output, garbage=0)

    with fitz.open(source) as before, fitz.open(output) as after:
        require(len(before) == len(after), "The number of report pages changed.")
        require(after.get_toc() == original_outline, "The report's bookmarks changed.")
        require(after.get_page_labels() == labels, "Page labels changed.")
        require(after.resolve_names() == originals, "Named destinations changed.")
        changed = {number: top for number, top, _, _ in PAGES}
        for index, (old, new) in enumerate(zip(before, after)):
            require(old.get_links() == new.get_links(), f"Links changed on page {index + 1}.")
            if index in changed:
                clips = [
                    fitz.Rect(0, 0, old.rect.width, changed[index]),
                    fitz.Rect(0, 786, old.rect.width, old.rect.height),
                ]
            else:
                require(
                    old.get_text() == new.get_text(), f"Unexpected text change on page {index + 1}."
                )
                clips = [old.rect]
            for clip in clips:
                matrix = fitz.Matrix(0.7, 0.7)
                require(
                    old.get_pixmap(matrix=matrix, clip=clip).samples
                    == new.get_pixmap(matrix=matrix, clip=clip).samples,
                    f"Unexpected visual change on page {index + 1}.",
                )
        required = (
            (1, "61.04%", "1.16%", "96.91%"),
            (54, "80.93%", "93.85%", "8 minutes 23 seconds"),
        )
        for index, *markers in required:
            contents = " ".join(after[index].get_text().split())
            require(
                all(marker in contents for marker in markers),
                f"Revised results missing from page {index + 1}.",
            )
        print(
            f"Verified {len(after)} pages; only the abstract and general conclusion body texts changed."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh destination for the verification step.")
    require(
        args.output.resolve() not in {args.source.resolve(), args.replacement.resolve()},
        "The source PDFs must remain unchanged during verification.",
    )
    replace_bodies(args.source, args.replacement, args.output)
