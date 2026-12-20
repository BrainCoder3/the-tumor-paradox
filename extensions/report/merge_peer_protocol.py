"""Append Appendix E to the 78-page extended reference report.

The original pages and their hyperlink annotations are retained. New index
text occupies only the unused space below Appendix D's index entries.
The candidate is verified before publication to a fresh output path.
"""

import argparse
from copy import deepcopy
import re
import tempfile
from pathlib import Path

import fitz
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject, TextStringObject


ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm"
LEFT, RIGHT = 68.03, 527.25
SIZE = 9.96
NAVY = (20 / 255, 39 / 255, 61 / 255)
BODY = (34 / 255, 45 / 255, 54 / 255)
BASE_PAGES = 78
FIRST_FOLIO = 72
CONTENTS_BASELINE = 690.0
LINE_STEP = 11.96


def require(condition, message):
    if not condition:
        raise ValueError(message)


def add_index_entries(document, appendix, figure_range=None, table_range=None):
    toc = appendix.get_toc()
    headings = [(title, number) for level, title, number in toc if level == 1]
    sections = [(title, number) for level, title, number in toc if level == 2]
    require(
        len(headings) == 1 and headings[0][1] == 1,
        "Appendix E must contain a single level-1 bookmark on its first page.",
    )
    require(bool(sections), "Appendix E must provide bookmarked sections for its Contents entries.")
    index_page = next(
        (
            number
            for title, number in sections
            if "figures" in title.casefold() and "tables" in title.casefold()
        ),
        None,
    )
    require(
        index_page is not None,
        "Appendix E needs a bookmarked supplementary list of figures and tables.",
    )
    regular_file = FONT_DIR / "lmroman10-regular.otf"
    bold_file = FONT_DIR / "lmroman10-bold.otf"
    regular, bold = (fitz.Font(fontfile=str(path)) for path in (regular_file, bold_file))

    def line(page, label, title, local_page, baseline, heading=False):
        page.insert_font(fontname="AppendixERegular", fontfile=str(regular_file))
        page.insert_font(fontname="AppendixEBold", fontfile=str(bold_file))
        font, name = (bold, "AppendixEBold") if heading else (regular, "AppendixERegular")
        start, text_x = (LEFT, LEFT + 15) if heading else (LEFT + 15, LEFT + 45)
        num = str(FIRST_FOLIO + local_page - 1)
        num_x = RIGHT - font.text_length(num, fontsize=SIZE)
        title_end = text_x + font.text_length(title, fontsize=SIZE)
        require(
            title_end <= num_x - 5, f"Appendix E index title exceeds available width: {title!r}"
        )
        page.insert_text((start, baseline), label, fontsize=SIZE, fontname=name, color=NAVY)
        page.insert_text(
            (text_x, baseline), title, fontsize=SIZE, fontname=name, color=NAVY if heading else BODY
        )
        if not heading:
            dot_step = regular.text_length(".  ", fontsize=SIZE)
            gap = num_x - title_end - 14
            if gap > dot_step:
                page.insert_text(
                    (title_end + 7, baseline),
                    ".  " * int(gap / dot_step),
                    fontsize=SIZE,
                    fontname=name,
                    color=BODY,
                )
        page.insert_text((num_x, baseline), num, fontsize=SIZE, fontname=name, color=BODY)
        page.insert_link(
            {
                "kind": fitz.LINK_GOTO,
                "from": fitz.Rect(start, baseline - 9, RIGHT + 1, baseline + 3),
                "page": BASE_PAGES + local_page - 1,
                "to": fitz.Point(0, 0),
            }
        )

    contents = document[3]
    title, local_page = headings[0]
    line(contents, "E", title, local_page, CONTENTS_BASELINE, True)
    # There is room for eight subsection lines while preserving the printed
    # Roman footer. If a future appendix is longer, retain a link to the full
    # supplementary register and list the leading seven sections.
    max_sections = 8
    listed = list(enumerate(sections, start=1))
    if len(listed) > max_sections:
        register = next(
            (
                entry
                for entry in listed
                if entry[1][1] == index_page
                and "figures" in entry[1][0].casefold()
                and "tables" in entry[1][0].casefold()
            ),
            None,
        )
        listed = listed[: max_sections - 1]
        if register not in listed:
            listed.append(register)
    for position, (number, (title, local_page)) in enumerate(listed, start=1):
        line(contents, f"E.{number}", title, local_page, CONTENTS_BASELINE + LINE_STEP * position)
    figure_title = (
        f"Additional figures {figure_range} (supplementary index)"
        if figure_range
        else "Additional figures (Appendix E supplementary index)"
    )
    table_title = (
        f"Additional tables {table_range} (supplementary index)"
        if table_range
        else "Additional tables (Appendix E supplementary index)"
    )
    line(document[4], "E", figure_title, index_page, 789.0)
    line(document[5], "E", table_title, index_page, 693.0)
    return {
        3: (678.0, CONTENTS_BASELINE + LINE_STEP * len(listed) + 5.0),
        4: (778.0, 794.0),
        5: (682.0, 698.0),
    }, len(listed) + 1


def normalize_link(link, offset=0, aliases=None):
    """Compare the link's destination and geometry independently of PDF xref IDs."""
    result = dict(link)
    result.pop("xref", None)
    result.pop("id", None)
    if result.get("kind") in (fitz.LINK_GOTO, fitz.LINK_NAMED) and result.get("page", -1) >= 0:
        result["page"] += offset
    if aliases is not None and result.get("nameddest") in aliases:
        result["nameddest"] = aliases[result["nameddest"]]
    for key, value in result.items():
        if isinstance(value, (fitz.Rect, fitz.Point)):
            result[key] = tuple(round(x, 4) for x in value)
        elif isinstance(value, float):
            result[key] = round(value, 4)
    return tuple(sorted(result.items()))


def compare_links(before, after, *, extra=0, offset=0, aliases=None):
    old = sorted((repr(normalize_link(link, offset, aliases)) for link in before.get_links()))
    new = sorted((repr(normalize_link(link)) for link in after.get_links()))
    for link in old:
        require(link in new, f"A preserved link changed on source page {before.number + 1}: {link}")
        new.remove(link)
    require(len(new) == extra, f"Unexpected new link count on source page {before.number + 1}.")


def compare_raster(before, after, region=None):
    matrix = fitz.Matrix(0.72, 0.72)
    if region is None:
        require(
            before.get_text() == after.get_text(),
            f"Page text changed at source page {before.number + 1}.",
        )
        require(
            before.get_pixmap(matrix=matrix).samples == after.get_pixmap(matrix=matrix).samples,
            f"Page rendering changed at source page {before.number + 1}.",
        )
        return
    start, end = region
    for clip in (
        fitz.Rect(0, 0, before.rect.width, start),
        fitz.Rect(0, end, before.rect.width, before.rect.height),
    ):
        require(
            before.get_pixmap(matrix=matrix, clip=clip).samples
            == after.get_pixmap(matrix=matrix, clip=clip).samples,
            f"Existing index content changed at source page {before.number + 1}.",
        )
    # Existing index words must all remain in their original reading sequence.
    original = before.get_text().split()
    changed = iter(after.get_text().split())
    require(
        all(any(word == candidate for candidate in changed) for word in original),
        f"Existing index text changed at source page {before.number + 1}.",
    )


def named_destinations(reader):
    destinations = {}
    for name, dest in reader.named_destinations.items():
        page = reader.get_destination_page_number(dest)
        values = tuple(
            str(dest.get(key)) for key in ("/Type", "/Left", "/Top", "/Right", "/Bottom", "/Zoom")
        )
        destinations[name] = page, values
    return destinations


def incoming_aliases(original_names, appendix_names):
    """Namespace collisions such as LaTeX's repeated Doc-Start."""
    aliases, used = {}, set(original_names)
    for name in sorted(appendix_names):
        alias = name
        while alias in used:
            alias = f"AppendixE:{alias}"
        aliases[name] = alias
        used.add(alias)
    return aliases


def direct_name_array(writer):
    """Capture the Appendix D leaf already present in the cloned name tree."""
    tree = writer.root_object["/Names"]["/Dests"].get_object()
    return ArrayObject(list(tree.get("/Names", [])))


def restore_named_destinations(writer, appendix, direct_base, aliases):
    """Keep the base name tree while adding incoming destinations under unique names.

    The D merger stored named destinations in a root leaf alongside the
    original Kids. Rebuilding a flat tree from pypdf would drop that leaf,
    including all of D's linked supplementary figure captions. Preserve the
    base tree and restore its direct leaf before adding E's own destinations.
    """
    entries = [(direct_base[i], direct_base[i + 1]) for i in range(0, len(direct_base), 2)]
    for title, destination in appendix.named_destinations.items():
        page = appendix.get_destination_page_number(destination)
        require(page >= 0, f"Cannot resolve named destination {title!r} in Appendix E.")
        array = destination.dest_array
        entries.append(
            (
                TextStringObject(aliases[title]),
                ArrayObject([writer.pages[BASE_PAGES + page].indirect_reference, *array[1:]]),
            )
        )
    direct = ArrayObject()
    for title, array in sorted(entries, key=lambda item: str(item[0])):
        direct.extend((title, array))
    tree = writer.root_object["/Names"]["/Dests"].get_object()
    tree[NameObject("/Names")] = direct

    def rename_destination(container, key):
        value = container.get(key)
        if isinstance(value, (NameObject, TextStringObject)):
            original = str(value).removeprefix("/") if isinstance(value, NameObject) else str(value)
            alias = aliases.get(original)
            if alias is not None and alias != original:
                container[NameObject(key)] = TextStringObject(alias)

    # The base's annotations never change. Only incoming named links may
    # need a new alias if its destination collides with a base destination.
    for page in writer.pages[BASE_PAGES:]:
        annotations = page.get("/Annots")
        if annotations is None:
            continue
        for reference in annotations.get_object():
            annotation = reference.get_object()
            rename_destination(annotation, "/Dest")
            action = annotation.get("/A")
            if action is not None:
                action = action.get_object()
                if action.get("/S") == "/GoTo":
                    rename_destination(action, "/D")


def verify(base_path, appendix_path, candidate_path, regions, contents_count):
    with (
        fitz.open(base_path) as base,
        fitz.open(appendix_path) as appendix,
        fitz.open(candidate_path) as combined,
    ):
        require(
            combined.page_count == base.page_count + appendix.page_count,
            "Incorrect merged page count.",
        )
        require(
            base.get_page_labels() == combined.get_page_labels(), "Original page labels changed."
        )
        require(combined[BASE_PAGES - 1].get_label() == "71", "Appendix D's ending label changed.")
        require(
            combined[BASE_PAGES].get_label() == str(FIRST_FOLIO),
            "Appendix E's first label must be 72.",
        )
        # get_links() mutates PyMuPDF's cached destination dictionaries by
        # adding a nameddest field. Freeze the initial semantic mappings.
        base_names, appendix_names, combined_names = (
            deepcopy(doc.resolve_names()) for doc in (base, appendix, combined)
        )
        aliases = incoming_aliases(base_names, appendix_names)
        for page in base:
            counterpart = combined[page.number]
            require(page.get_label() == counterpart.get_label(), "A base-page label changed.")
            compare_raster(page, counterpart, regions.get(page.number))
            extra = contents_count if page.number == 3 else int(page.number in (4, 5))
            compare_links(page, counterpart, extra=extra)
        require(
            combined.get_toc()[: len(base.get_toc())] == base.get_toc(),
            "Existing outline bookmarks changed.",
        )
        # Verify each appended page, all its local links, and its printed folio.
        appended_toc = [
            [level, title, number + BASE_PAGES] for level, title, number in appendix.get_toc()
        ]
        require(
            combined.get_toc()[len(base.get_toc()) :] == appended_toc,
            "Appendix E bookmark hierarchy or destinations changed.",
        )
        for page in appendix:
            shifted = combined[BASE_PAGES + page.number]
            expected = str(FIRST_FOLIO + page.number)
            require(shifted.get_label() == expected, f"Expected merged PDF label {expected}.")
            compare_raster(page, shifted)
            compare_links(page, shifted, offset=BASE_PAGES, aliases=aliases)
            # The footer text is inside the printed page itself, distinct from PDF page labels.
            footer = [block[4].strip() for block in page.get_text("blocks") if block[1] > 780]
            require(
                expected in footer,
                f"Appendix E printed footer must be {expected}; found {footer!r}.",
            )
        for name, value in base_names.items():
            require(
                combined_names.get(name) == value,
                f"Existing resolved named destination changed: {name!r}.",
            )
        for name, value in appendix_names.items():
            shifted = dict(value)
            if shifted.get("page", -1) >= 0:
                shifted["page"] += BASE_PAGES
            actual = combined_names.get(aliases[name])
            require(
                actual == shifted,
                f"Appended resolved destination changed: {name!r}, expected {shifted!r}, got {actual!r}.",
            )
        total = combined.page_count

    original_dest = named_destinations(PdfReader(str(base_path)))
    final_dest = named_destinations(PdfReader(str(candidate_path)))
    for name, value in original_dest.items():
        require(final_dest.get(name) == value, f"Original named destination changed: {name!r}.")
    print(
        f"Verified all {BASE_PAGES} base pages and their links, {len(base_names)} resolved named destinations, "
        f"and {total - BASE_PAGES} appended pages; printed folios continue at 72. Total: {total} pages."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "report/final_report_extended.pdf")
    parser.add_argument("--appendix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", help="Optional printed figure range, e.g. E.1-E.5")
    parser.add_argument("--tables", help="Optional printed table range, e.g. E.1-E.7")
    args = parser.parse_args()
    for named in (args.figures, args.tables):
        if named:
            require(
                bool(re.fullmatch(r"E\.\d+(?:-E\.\d+)?", named)), "Invalid printed index range."
            )
    require(
        args.base.resolve() != args.output.resolve()
        and args.appendix.resolve() != args.output.resolve(),
        "The base and source appendix must remain unchanged.",
    )
    require(
        not args.output.exists(),
        "Choose a fresh output path; existing reports are never overwritten.",
    )
    require(args.output.parent.is_dir(), "Output directory does not exist.")
    with fitz.open(args.base) as base, fitz.open(args.appendix) as appendix:
        require(
            base.page_count == BASE_PAGES and base[-1].get_label() == "71",
            "Expected the verified 78-page report containing Appendix D.",
        )
        require(appendix.page_count >= 1, "Appendix E must include actual pages.")
        require(
            "D Additional experiments" in base[3].get_text().replace("\n", " "),
            "The existing Contents page does not contain Appendix D.",
        )
        with tempfile.TemporaryDirectory(
            prefix=".protocol-merge-", dir=args.output.parent
        ) as scratch:
            scratch = Path(scratch)
            intermediate, candidate = scratch / "merged.pdf", scratch / "indexed.pdf"
            writer = PdfWriter(clone_from=str(args.base))
            direct_base = direct_name_array(writer)
            writer.append(str(args.appendix), import_outline=True)
            aliases = incoming_aliases(base.resolve_names(), appendix.resolve_names())
            restore_named_destinations(writer, PdfReader(str(args.appendix)), direct_base, aliases)
            with intermediate.open("wb") as stream:
                writer.write(stream)
            with fitz.open(intermediate) as combined:
                combined.set_page_labels(base.get_page_labels())
                regions, count = add_index_entries(combined, appendix, args.figures, args.tables)
                combined.save(candidate, garbage=0)
            verify(args.base, args.appendix, candidate, regions, count)
            candidate.rename(args.output)
    print(f"Written verified extended PDF: {args.output}")


if __name__ == "__main__":
    main()
