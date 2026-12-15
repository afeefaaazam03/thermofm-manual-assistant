"""Mark a quote in yellow on its manual page. Works on a temporary copy; the manual itself is never changed."""
import re, shutil, tempfile
from difflib import SequenceMatcher
from pathlib import Path
import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)
PLAIN = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_LIGATURES & ~pymupdf.TEXT_PRESERVE_IMAGES
SHORTEST = 12            # ignore chance matches shorter than this many letters


def squash(text):
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def letters(page):
    """Letters and digits of the page in reading order, and (line number, box) for each."""
    text, where, n = [], [], 0
    for block in page.get_text("rawdict", flags=PLAIN)["blocks"]:
        for line in block.get("lines", []):
            n += 1
            for span in line["spans"]:
                for c in span["chars"]:
                    for x in squash(c["c"]):
                        text.append(x)
                        where.append((n, pymupdf.Rect(c["bbox"])))
    return "".join(text), where


def find(text, quote):
    """[(start, end)] of the quote in the page text. In pieces when the page order differs or it runs over a page end."""
    at = text.find(quote)
    if at >= 0:
        return [(at, at + len(quote))]
    blocks = SequenceMatcher(None, text, quote, autojunk=False).get_matching_blocks()
    return [(b.a, b.a + b.size) for b in blocks if b.size >= SHORTEST]


def mark(pdf, quote, first, last):
    """Return (PDF bytes with the quote highlighted, share of the quote that was marked). Pages count from 1."""
    q, done = squash(quote), 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "marked.pdf"
        shutil.copyfile(pdf, copy)
        with pymupdf.open(copy) as doc:
            for number in range(max(first, 1), min(last, first + 2, len(doc)) + 1):
                page = doc[number - 1]
                text, where = letters(page)
                lines = {}
                for a, b in find(text, q):
                    done += b - a
                    for n, box in where[a:b]:
                        lines[n] = lines[n] | box if n in lines else box
                if lines:
                    note = page.add_highlight_annot(quads=[box.quad for box in lines.values()])
                    note.set_colors(stroke=(1, 0.88, 0.2))
                    note.update()
            if not done:
                return None, 0
            if not doc.can_save_incrementally():
                return doc.tobytes(), min(done / len(q), 1)
            doc.saveIncr()                         # adds the marks at the end; rewriting a large file takes far longer
        return copy.read_bytes(), min(done / len(q), 1)
