"""Step 1: cut the manuals into labelled passages (manual + section + page) and index them.

Usage: python build_index.py
To add a manual: put the PDF in the folder above and add a line to MANUALS.
"decimal" = sections like 9.3.8      "outline" = sections like 8. > a. > (1) > (a) > (i)
"bookmarks" = use the PDF's own bookmarks as sections      "numbered" = short heading lines like "4.2 Thermography"
The last item limits a big manual to the PDF pages that matter here (None = all of it).
"""
import json, re, subprocess, sys
import numpy as np
from collections import Counter
from pypdf import PdfReader
from rag import HERE, INDEX, VECTORS, embed, squash

MANUALS = [
    ("AC 43-214A", "Repairs and alterations to composite and bonded aircraft structure", "AC_43-214A.pdf", "decimal", None),
    ("AC 20-107B", "Composite aircraft structure", "AC20-107B.pdf", "outline", None),
    # chapters 3 to 6: fibreglass and plastics, metal structure, nondestructive inspection, corrosion
    ("AC 43.13-1B", "Aircraft inspection and repair, chapters 3 to 6", "FAA_AC_43.13-1B_full.pdf", "bookmarks", [(119, 355)]),
    # chapters 4 and 7: metal structural repair, composites
    ("FAA-H-8083-31B", "Airframe handbook, chapters 4 and 7", "FAA-H-8083-31B_Airframe.pdf", "bookmarks", [(163, 276), (338, 395)]),
    ("NASA TM-2020-220568", "Nondestructive evaluation handbook for composites", "NASA-TM-2020-220568_NDE_handbook_composites.pdf", "numbered", None),
    ("NASA TM-2014-218560", "Inspection of additively manufactured parts", "NASA-TM-2014-218560_NDE_additive_manufacturing.pdf", "bookmarks", None),
    ("NASA CR-1999-208189", "Thermography methods for composites", "NASA-CR-1999-208189_thermography_composites.pdf", "numbered", None),
]
MAX_WORDS = 220

SUB = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.? +([A-Z].*)")
TOP = re.compile(r"^(\d{1,2}) +([A-Z][A-Z ,&()-]{4,}[A-Z)].*)")
HEADER = re.compile(r"\d+/\d+/\d+ AC [\w.-]+|AC [\w.-]+ \d+/\d+/\d+|Page [\dA-Z-]+")


def read_lines(pdf):
    """Yield (pdf page, printed page label, text) for each line, without headers and blank forms."""
    for pno, page in enumerate(PdfReader(pdf).pages, 1):
        text = page.extract_text() or ""
        if text.count("_" * 20) >= 3:
            continue
        lines = [re.sub(r"\s+", " ", l.replace("­", "")).strip() for l in text.splitlines()]
        label = next((m[1] for l in lines[:4] if (m := re.fullmatch(r"Page ([\dA-Z-]+)", l))), str(pno))
        for l in lines:
            if l and l != str(pno) and not HEADER.fullmatch(l):
                yield pno, label, l


def heading_title(text, max_words=12):
    t = re.match(r"(.{2,90}?) ?[.:](?: |$)", text)
    return t[1] if t and len(t[1].split()) <= max_words else ""


class Decimal:
    """9 > 9.3 > 9.3.8. A number only counts if it can follow the current one, so a wrapped
    cross-reference such as 'paragraph 5.3.3' is not mistaken for a heading."""
    def __init__(self):
        self.cur, self.titles = "0", {}

    def heading(self, line):
        m = SUB.match(line) or TOP.match(line)
        if not m or not self.follows(m[1]):
            return None
        num = self.cur = m[1]
        # untitled sub-paragraphs (6.2.5.1) take the parent's title
        title = heading_title(m[2], 12 if num.count(".") < 3 else 5) or self.titles.get(num.rpartition(".")[0], "")
        self.titles[num] = title
        parts = num.split(".")
        return num, title, [self.titles.get(".".join(parts[:i]), "") for i in range(1, len(parts) + 1)]

    def follows(self, new):
        n, c = ([int(x) for x in s.split(".")] for s in (new, self.cur))
        if n <= c:
            return False
        if len(n) > len(c):
            return n[:len(c)] == c and all(x == 1 for x in n[len(c):])
        return n[:-1] == c[:len(n) - 1] and n[-1] == c[len(n) - 1] + 1


class Outline:
    """8. > a. > (1) > (a) > (i), with appendices that restart the numbering."""
    ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
    LEVELS = [(r"(\d{1,2})\.", int), (r"([a-z])\.", lambda s: ord(s) - 96), (r"\((\d{1,2})\)", int),
              (r"\(([a-z])\)", lambda s: ord(s) - 96), (r"\(([ivx]+)\)", lambda s: Outline.ROMAN.index(s) + 1)]

    def __init__(self):
        self.app, self.stack = "", []              # stack of (marker, value, title)

    def heading(self, line):
        if m := re.match(r"Appendix (\d+)\. +([A-Z].*)", line):
            self.app, self.stack = (f"Appendix {m[1]}", m[2].strip(" .")), []
            return self.app[0], self.app[1], [self.app[1]]
        if "----" in line or len(re.findall(r"\b\d{3,4}\b", line)) >= 4:      # table row
            return None
        for lvl in range(min(len(self.stack), 4), -1, -1):
            m = re.match(self.LEVELS[lvl][0] + r"(?: +(.*)|$)", line)
            if not m:
                continue
            try:
                val = self.LEVELS[lvl][1](m[1])
            except ValueError:
                continue
            prev = self.stack[lvl][1] if lvl < len(self.stack) else 0
            if val != prev + 1 or (lvl == 0 and not re.match(r"[A-Z“\"]", m[2] or "")):
                continue
            self.stack = self.stack[:lvl] + [(m[1], val, heading_title(m[2] or ""))]
            marks = [s[0] for s in self.stack]
            num = marks[0] + ("." + marks[1] if len(marks) > 1 else "") + "".join(f"({x})" for x in marks[2:])
            titles = ([self.app[1]] if self.app else []) + [s[2] for s in self.stack]
            return (f"{self.app[0]}, {num}" if self.app else num), next((t for t in reversed(titles) if t), ""), titles
        return None


def page_texts(pdf):
    """Text of each page in reading order, also for two-column pages."""
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return out.stdout.decode("utf-8", "replace").split("\f")


def sentences(text):
    """Break paragraphs into sentences so a long one can be split between passages."""
    out = []
    for p in re.split(r"(?<=[a-z0-9)][.;?]) +(?=[A-Z(\u2022])", text):
        w = p.split()
        out += [" ".join(w[i:i + 150]) for i in range(0, len(w), 150)]     # tables can be one endless line
    return out


def bookmarks(pdf):
    """{pdf page: [(depth, title)]}"""
    reader, marks = PdfReader(pdf), {}

    def walk(items, depth=0):
        for it in items:
            if isinstance(it, list):
                walk(it, depth + 1)
                continue
            try:
                page = reader.get_destination_page_number(it) + 1
            except Exception:
                continue
            title = re.sub(r"\s+", " ", it.title or "").strip()
            if title and not re.match(r"AC_|Figure \d|Table \d", title):
                marks.setdefault(page, []).append((depth, title))
    walk(reader.outline)
    return marks


def read_large(pdf, style, ranges):
    """Sections of a big manual, from its bookmarks or from short numbered heading lines."""
    marks = bookmarks(pdf) if style == "bookmarks" else {}
    start = {"section": "opening pages", "title": "", "path": "", "lines": []}
    secs, stack, last = [start], [], [0]
    for pno, text in enumerate(page_texts(pdf), 1):
        todo = list(marks.get(pno, []))
        if ranges and not any(a <= pno <= b for a, b in ranges):
            continue
        lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
        lines = [l for l in lines if l]
        label = str(pno)
        for l in lines[-4:][::-1] + lines[:3]:
            if m := re.fullmatch(r"(?:Page )?(\d{1,2}-\d{1,3}|\d{1,3}|[ivx]+)", l):
                label = m[1]
                break
        if any("....." in l for l in lines) and sum("....." in l for l in lines) > 4:      # table of contents
            continue
        for l in lines:
            if HEADER.fullmatch(l) or re.fullmatch(r"(?:Page |Par )?[\divx]+(?:-\d+)?[a-z]?|\d+/\d+/\d+|AC 43\.13-1B.*", l):
                continue
            head = None
            if style == "bookmarks":
                for i, (depth, title) in enumerate(todo):
                    k = squash(title)[:24]
                    if len(k) > 2 and squash(l).startswith(k):
                        head, todo = (depth, title), todo[i + 1:]
                        break
            elif m := re.fullmatch(r"(\d{1,2}(?:\.\d{1,2}){0,3})\.? +([A-Z][^.]{3,80})", l):
                nums = [int(x) for x in m[1].split(".")]
                if nums > last and nums[0] - last[0] <= 1 and nums[0] < 12 and len(l.split()) <= 12:
                    head, last = (len([n for n in nums if n]), l), nums
            if head:
                depth, title = head
                stack = [s for s in stack if s[0] < depth] + [(depth, title)]
                names = [shorten(t) for _, t in stack]
                # paragraph number and letter, such as 5-98 and a(1), where the manual has them
                num = letter = item = ""
                for t in names:
                    if m := re.match(r"(\d{1,2}-\d{1,3})\b", t):
                        num, letter, item = m[1], "", ""
                    elif m := re.match(r"([a-z])\. ", t):
                        letter, item = m[1], ""
                    elif m := re.match(r"(\(\w{1,3}\)) ", t):
                        item = m[1]
                section = num + ("." if letter or item else "") + letter + item if num else names[-1]
                secs.append({"section": section, "title": names[-1], "path": " > ".join(dict.fromkeys(names)), "lines": []})
            for part in sentences(l):
                secs[-1]["lines"].append((pno, label, part))
    return secs


def shorten(title):
    """Some bookmarks hold the whole first sentence; keep the heading part."""
    m = re.match(r"((?:\d{1,2}-\d{1,3}\.|[a-z]\.|\(\w{1,3}\))? ?.{3,80}?)(?:[.:;] |\.$|$)", title)
    return (m[1] if m else title[:80]).strip()


def read_sections(pdf, style, ranges=None):
    """A section is {section, title, path, lines}."""
    if style in ("bookmarks", "numbered"):
        return read_large(pdf, style, ranges)
    parser = {"decimal": Decimal, "outline": Outline}[style]()
    secs = [{"section": "front page", "title": "", "path": "Front page", "lines": []}]
    for pno, label, line in read_lines(pdf):
        if h := parser.heading(line):
            secs.append({"section": h[0], "title": h[1], "lines": [],
                         "path": " > ".join(dict.fromkeys(t for t in h[2] if t))})
        secs[-1]["lines"].append((pno, label, line))
    return secs


def split(sec):
    """Split a long section, only where a list item or sentence starts. Each definition stands alone."""
    parts, cur, n = [], [], 0
    for ln in sec["lines"]:
        item = re.match(r"\d{1,2}\. [A-Z]|[•] ", ln[2])
        new_term = item and sec["title"].upper() == "DEFINITIONS"
        w = len(ln[2].split())
        if cur and (new_term or n + w > MAX_WORDS and (item or cur[-1][2].endswith(".") or n + w > 320)):
            parts.append(cur); cur, n = [], 0
        cur.append(ln); n += w
    return parts + [cur] if cur else parts


def segments(sec, lines):
    segs = []
    for pno, label, line in lines:
        if not segs or segs[-1]["page"] != pno:
            segs.append({"section": sec["section"], "title": sec["title"], "page": pno, "label": label, "text": line})
        else:
            segs[-1]["text"] += " " + line
    return segs


def size(segs):
    return sum(len(s["text"].split()) for s in segs)


def is_references(segs):
    """Bibliographies match many searches but answer nothing."""
    t = " ".join(s["text"] for s in segs)
    return len(re.findall(r"\bvol\.|\bpp\.|\bet al|Proc\.|Journal|Conference|; and [A-Z]", t, re.I)) > size(segs) / 30


def printed_labels(labels):
    """Correct {pdf page: label} where the printed number could not be read, using the pages around it."""
    fixed = dict(labels)
    plain = {p: int(l) for p, l in labels.items() if l.isdigit()}
    offsets = Counter(p - n for p, n in plain.items() if p != n)
    if offsets:
        shift, times = offsets.most_common(1)[0]
        body = [p for p in labels if p > shift and not re.fullmatch(r"[ivx]+", labels[p])]
        if shift > 0 and times >= 0.5 * len(body):                  # one numbering for the whole manual
            return fixed | {p: str(p - shift) for p in body}
    for p in plain:                                                # numbering by chapter, such as 7-4
        near = [re.fullmatch(r"(\d+)-(\d+)", labels.get(p + d, "")) for d in (-1, 1)]
        if all(near) and near[0][1] == near[1][1] and int(near[1][2]) - int(near[0][2]) == 2:
            fixed[p] = f"{near[0][1]}-{int(near[0][2]) + 1}"
    return fixed


def chunk(doc, pdf, style, ranges=None):
    out, group = [], None
    for sec in read_sections(pdf, style, ranges):
        for part in split(sec):
            segs = segments(sec, part)
            # outline manuals have many tiny sub-items: keep neighbours under one heading together
            m = re.match(r"(?:Appendix \d+, )?\d+(?:\.[a-z])?", sec["section"])
            g = m[0] if style == "outline" and m and "Definitions" not in sec["path"] else None
            if style == "bookmarks":
                g = " > ".join(sec["path"].split(" > ")[:3])
            if g and g == group and size(out[-1]["segs"]) + size(segs) <= MAX_WORDS:
                out[-1]["segs"] += segs
                continue
            group = g
            out.append({"doc": doc, "path": sec["path"], "segs": segs})
    if style in ("bookmarks", "numbered"):
        out = [c for c in out if not is_references(c["segs"])]
    return [c for c in out if size(c["segs"]) >= 8 or "Definitions" in c["path"]]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    chunks, docs = [], {}
    for doc, title, name, style, ranges in MANUALS:
        pdf = HERE.parent / name
        new = chunk(doc, pdf, style, ranges)
        if sum(size(c["segs"]) for c in new) < 1000:
            sys.exit(f"{name}: almost no text found. It may be a scan that needs OCR, or only a web page.")
        print(f"{doc}: {len(new)} passages, {len({s['section'] for c in new for s in c['segs']})} sections")
        labels = printed_labels({s["page"]: s["label"] for c in new for s in c["segs"]})
        for seg in (s for c in new for s in c["segs"]):
            seg["label"] = labels[seg["page"]]
        docs[doc] = {"title": title, "file": name}
        chunks += new
    texts = [f"search_document: {c['doc']} {c['path']}\n{' '.join(s['text'] for s in c['segs'])}" for c in chunks]
    parts = []
    for i in range(0, len(texts), 64):
        parts.append(embed(texts[i:i + 64]))
        print(f"  indexed {min(i + 64, len(texts))} of {len(texts)}", flush=True)
    vecs = np.concatenate(parts)
    INDEX.parent.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps({"docs": docs, "chunks": chunks}, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(VECTORS, vecs)
