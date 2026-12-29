"""Assemble the compact report and restore its original navigation."""

import argparse
from pathlib import Path

import fitz


LEFT, RIGHT = 68.0, 527.2
BODY = (0.133, 0.176, 0.212)
UNCHANGED = set(range(65)) - {1, 3, 4, 5, 54}


def fonts():
    directory = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm"
    result = {}
    for bold, name, builtin in (
        (False, "lmroman10-regular.otf", "tiro"),
        (True, "lmroman10-bold.otf", "tibo"),
    ):
        path = directory / name
        result[bold] = (
            (fitz.Font(fontfile=str(path)), str(path))
            if path.is_file()
            else (fitz.Font(builtin), None)
        )
    return result


def line(page, baseline, label, title, folio, target, font_set, bold=False, size=9.96):
    font, path = font_set[bold]
    face = ("LMbold" if bold else "LMregular") if path else ("tibo" if bold else "tiro")
    if path:
        page.insert_font(fontname=face, fontfile=path)
    start = LEFT if bold else LEFT + 15
    position = start + 35
    number_x = RIGHT - font.text_length(str(folio), fontsize=size)
    page.insert_text((start, baseline), label, fontname=face, fontsize=size, color=BODY)
    page.insert_text(
        (position, baseline), title, fontname=face, fontsize=size, color=BODY
    )
    end = position + font.text_length(title, fontsize=size)
    if end + 8 > number_x:
        raise ValueError(f"Index entry is too wide: {title}")
    if not bold:
        dots = " . " * int(
            (number_x - end - 10) / font.text_length(" . ", fontsize=size)
        )
        page.insert_text(
            (end + 5, baseline), dots, fontname=face, fontsize=size, color=BODY
        )
    page.insert_text(
        (number_x, baseline), str(folio), fontname=face, fontsize=size, color=BODY
    )
    page.insert_link(
        {
            "kind": fitz.LINK_GOTO,
            "from": fitz.Rect(start, baseline - size, RIGHT + 1, baseline + 2),
            "page": target,
            "to": fitz.Point(0, 0),
        }
    )


def add_contents(document, appendices, font_set):
    page = document[3]
    page.add_redact_annot(fitz.Rect(65, 550, 531, 748), fill=(1, 1, 1), cross_out=False)
    page.apply_redactions(images=0, graphics=0)
    chapter = ord("C")
    section = 0
    entries = appendices.get_toc()
    if len(entries) > 20:
        raise ValueError("Appendix headings exceed the contents page.")
    for position, (level, title, source_page) in enumerate(entries):
        if level == 1:
            chapter += 1
            section = 0
            label = chr(chapter)
        else:
            section += 1
            label = f"{chr(chapter)}.{section}"
        line(
            page,
            565.0 + position * 11.55,
            label,
            title,
            58 + source_page,
            64 + source_page,
            font_set,
            bold=level == 1,
        )


def add_caption_index(
    document, appendices, font_set, kind, rows, page_index, start, spacing, size
):
    page = document[page_index]
    top = 681 if kind == "Figure" else 658
    page.add_redact_annot(fitz.Rect(65, top, 531, 798), fill=(1, 1, 1), cross_out=False)
    page.apply_redactions(images=0, graphics=0)
    for number, (label, title) in enumerate(rows):
        targets = [
            i
            for i, page in enumerate(appendices)
            if f"{kind} {label}:" in page.get_text()
        ]
        if label.startswith(("B.", "C.")):
            folio = {"B.1": 52, "B.2": 53, "C.1": 55, "C.2": 55, "C.3": 56}[label]
            targets = [folio - 59]
            if f"{kind} {label}:" not in document[folio + 6].get_text():
                raise ValueError(f"Missing original {kind} {label}.")
        if len(targets) != 1:
            raise ValueError(f"Expected one caption for {kind} {label}: {targets}")
        line(
            page,
            start + number * spacing,
            label,
            title,
            59 + targets[0],
            65 + targets[0],
            font_set,
            size=size,
        )


def restore_links(document, reference):
    count = 0
    for i in range(65):
        if i in {0, 1, 54}:
            continue
        destination = document[i]
        existing = destination.get_links()
        for original in reference[i].get_links():
            if i == 4 and original["from"].y0 > 681:
                continue
            if (
                original["kind"] in (fitz.LINK_GOTO, fitz.LINK_NAMED)
                and 0 <= original.get("page", -1) < 65
            ):
                if any(
                    item.get("page") == original["page"]
                    and item["from"] == original["from"]
                    for item in existing
                ):
                    continue
                link = {
                    "kind": fitz.LINK_GOTO,
                    "from": original["from"],
                    "page": original["page"],
                    "to": original.get("to", fitz.Point(0, 0)),
                }
            elif original["kind"] == fitz.LINK_URI:
                if any(
                    item.get("uri") == original["uri"]
                    and item["from"] == original["from"]
                    for item in existing
                ):
                    continue
                link = {
                    "kind": fitz.LINK_URI,
                    "from": original["from"],
                    "uri": original["uri"],
                }
            else:
                continue
            destination.insert_link(link)
            count += 1
    return count


def assemble(base_path, reference_path, build, output):
    with (
        fitz.open(base_path) as base,
        fitz.open(reference_path) as reference,
        fitz.open(build / "abs.pdf") as abstract,
        fitz.open(build / "concl.pdf") as conclusion,
        fitz.open(build / "app.pdf") as appendices,
        fitz.open() as document,
    ):
        if len(base) != 73 or len(reference) < 65:
            raise ValueError("Expected the 73-page base and the original 65-page study.")
        if len(abstract) != 1 or len(conclusion) != 1 or not 8 <= len(appendices) <= 15:
            raise ValueError(
                "Compile a one-page abstract, a one-page conclusion and 8 to 15 appendix pages."
            )
        expected_pages = 65 + len(appendices)
        document.insert_pdf(base, from_page=0, to_page=0)
        document.insert_pdf(abstract)
        document.insert_pdf(base, from_page=2, to_page=53)
        document.insert_pdf(conclusion)
        document.insert_pdf(base, from_page=55, to_page=64)
        document.insert_pdf(appendices)
        document.set_metadata({
            **base.metadata,
            "subject": "Patient-level MRI classification, tumor occlusion and progressive fine-tuning",
            "keywords": "MRI; CNN; Grad-CAM; patient-level evaluation; transfer learning",
        })
        document.set_page_labels(
            [label for label in reference.get_page_labels() if label["startpage"] < 65]
        )
        document.set_toc(
            [entry for entry in reference.get_toc() if entry[2] <= 65]
            + [[level, title, page + 65] for level, title, page in appendices.get_toc()]
        )
        font_set = fonts()
        add_contents(document, appendices, font_set)
        add_caption_index(
            document,
            appendices,
            font_set,
            "Figure",
            [
                ("B.1", "Pooled development patient confusion counts"),
                ("B.2", "Pooled development slice confusion counts"),
                ("C.1", "Coordinate-convention diagnostic"),
                ("C.2", "Illustrative glioma input representations"),
                ("C.3", "Illustrative pituitary tumor input representations"),
                ("D.1", "Validation macro F1 of the regularization arms"),
                ("D.2", "Geometry and slice-count baselines"),
                ("D.3", "Reliability plots before and after calibration"),
                ("D.4", "Patient confusion matrices after one epoch"),
                ("F.1", "Validation macro F1 during progressive fine-tuning"),
            ],
            4,
            694,
            11.1,
            9.5,
        )
        add_caption_index(
            document,
            appendices,
            font_set,
            "Table",
            [
                ("D.1", "Transfer learning with MobileNetV3-Small"),
                ("D.2", "Regularization experiment"),
                ("D.3", "Patient-level annotation-only baselines"),
                ("D.4", "Models trained with the tumor visible or hidden"),
                ("D.5", "Patient labels and probability drop after occlusion"),
                ("D.6", "Calibration metrics before and after scaling"),
                ("D.7", "Test results after one epoch"),
                ("E.1", "Main scripts of the project"),
                ("F.1", "Patient results for the interactive comparison"),
                ("F.2", "Three predictions on the same MRI slice"),
            ],
            5,
            671,
            11.4,
            9.96,
        )
        restored = restore_links(document, reference)
        bibliography = document.reload_page(document[55])
        ledger = next(page - 1 for _, title, page in document.get_toc() if title == 'Experiment Ledger and Runtime Checks')
        for link in bibliography.get_links():
            uri = link.get('uri')
            if uri == 'https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit':
                link['uri'] = ('https://github.com/OUSSAMA-444444/the-tumor-paradox/blob/'
                               'feat/interactive-mri-platform/notbooks/phase_6_training_kaggle.ipynb')
                bibliography.update_link(link)
            elif uri == 'https://www.kaggle.com/datasets/touateoussama/tp-p6-v1-reports':
                link.pop('uri')
                link.update(kind=fitz.LINK_GOTO, page=ledger, to=fitz.Point(0, 0), zoom=0)
                bibliography.update_link(link)
        document.save(output, garbage=3, deflate=True)
    with fitz.open(base_path) as base, fitz.open(output) as result:
        if len(result) != expected_pages or result[-1].get_label() != str(expected_pages - 7):
            raise ValueError("Incorrect report pagination.")
        matrix = fitz.Matrix(0.5, 0.5)
        for i in sorted(UNCHANGED):
            if (
                base[i].get_text() != result[i].get_text()
                or base[i].get_pixmap(matrix=matrix).samples
                != result[i].get_pixmap(matrix=matrix).samples
            ):
                raise ValueError(f"Historical page {i + 1} changed unexpectedly.")
        if not any(
            title == "Glossary and Reproduction Guide"
            for _, title, _ in result.get_toc()
        ):
            raise ValueError("New bookmarks are missing.")
        links = sum(len(page.get_links()) for page in result)
        if any(
            not 0 <= link.get("page", -1) < len(result)
            for page in result
            for link in page.get_links()
            if link["kind"] == fitz.LINK_GOTO
        ):
            raise ValueError("A link targets an invalid page.")
        print(
            f"Verified {len(result)} pages, {len(result.get_toc())} bookmarks and {links} links. Restored {restored} original links."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    assemble(args.base, args.original, args.build, args.output)


if __name__ == "__main__":
    main()
