"""Step 2: find passages, answer only from them, and check every citation.

Usage: python rag.py "your question"
"""
import json, math, re, sys, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
INDEX, VECTORS = HERE / "index" / "chunks.json", HERE / "index" / "vectors.npy"
OLLAMA = "http://127.0.0.1:11434"
LLM, EMBEDDER = "qwen3:4b-instruct", "nomic-embed-text"
TOP_K = 5
# Two-column book: the text order mixes columns, so a section name can be wrong. Cite the page only.
PAGE_ONLY = {"FAA-H-8083-31B"}
STOP = set("a an and are as at be by can do does for from how i if in is it its of on or that the their "
           "this to what when where which who why will with should must may mo".split())


def post(path, body):
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def embed(texts):
    v = np.array(post("/api/embed", {"model": EMBEDDER, "input": texts})["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def words(text):
    toks = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())
    toks += [p for t in toks if "-" in t for p in t.split("-")]
    return [re.sub(r"(?<=[a-z]{3})(?:ing|ed|es|s)$", "", t) for t in toks if t not in STOP]


def squash(text):
    """Letters and digits only: PDF text can have stray spaces inside words ('th is')."""
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def full(chunk):
    return " ".join(s["text"] for s in chunk["segs"])


class Manual:
    def __init__(self):
        data = json.loads(INDEX.read_text(encoding="utf-8"))
        self.docs, self.chunks = data["docs"], data["chunks"]
        self.vecs = np.load(VECTORS)
        self.tf = [Counter(words(c["doc"] + " " + c["path"] + " " + full(c))) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.df = Counter(w for t in self.tf for w in t)

    def bm25(self, q, k1=1.5, b=0.75):
        n, avg, out = len(self.tf), sum(self.len) / len(self.len), np.zeros(len(self.tf))
        for w in set(words(q)):
            idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
            for i, t in enumerate(self.tf):
                if t[w]:
                    out[i] += idf * t[w] * (k1 + 1) / (t[w] + k1 * (1 - b + b * self.len[i] / avg))
        return out

    def search(self, q, k=TOP_K, mode="hybrid"):
        """Keyword rank + meaning rank, merged with reciprocal rank fusion."""
        ranks = []
        if mode in ("hybrid", "keyword"):
            ranks.append(np.argsort(-self.bm25(q), kind="stable"))
        if mode in ("hybrid", "vector"):
            ranks.append(np.argsort(-(self.vecs @ embed(["search_query: " + q])[0]), kind="stable"))
        score = Counter()
        for order in ranks:
            for r, i in enumerate(order):
                score[int(i)] += 1 / (20 + r)
        return [self.chunks[i] for i, _ in score.most_common(k)]

    def answer(self, q, hits=None):
        hits = hits or self.search(q)
        context = "\n\n".join(f"[{n}] {c['doc']}, {c['path']}\n{full(c)}"
                              for n, c in enumerate(hits, 1))
        r = post("/api/chat", {
            "model": LLM, "stream": False, "format": SCHEMA, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 900},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"PASSAGES\n{context}\n\nQUESTION: {q}"}]})
        try:
            out = json.loads(r["message"]["content"])
        except json.JSONDecodeError:
            out = {"found": False, "points": []}
        points, dropped = [], 0
        for p in out["points"] if out["found"] else []:
            cite = locate(p["quote"], hits, p["passage"])
            # every number in the answer must be in the quoted text
            if cite and set(re.findall(r"\d+(?:\.\d+)?", p["text"])) <= set(
                    re.findall(r"\d+(?:\.\d+)?", p["quote"] + " " + cite["section"])):
                if changes_strength(p["quote"], p["text"]):
                    p["text"] = ""                # show the manual's own words only
                points.append({"text": p["text"], "quote": p["quote"], **cite})
            else:
                dropped += 1
        return {"question": q, "found": bool(points), "points": points, "dropped": dropped,
                "sources": [source(c["doc"], c["segs"][0], c["segs"][0]) for c in hits]}


STRENGTH = ["must", "shall", "should", "may", "typically", "generally", "normally", "usually", "recommend", "not allowed"]


def changes_strength(quote, text):
    """True if the rewording adds or loses a word like 'must' or 'may', which changes what the manual requires."""
    has = lambda w, s: re.search(rf"\b{w}", s.lower()) is not None
    return any(has(w, quote) != has(w, text) for w in STRENGTH)


def source(doc, first, last):
    """Where a quote starts and ends. 'page' is the PDF page; 'label' is the page number printed on it."""
    return {"doc": doc, "section": "" if doc in PAGE_ONLY else first["section"], "title": first["title"], "page": first["page"],
            "page_end": last["page"], "label": first["label"], "label_end": last["label"]}


def locate(quote, hits, n):
    """Find the quote in the passages; manual, section and page come from where it is, not from the model."""
    q = squash(quote)
    if len(q) < 12:
        return None
    for c in ([hits[n - 1]] if 1 <= n <= len(hits) else []) + hits:
        parts = [squash(s["text"]) for s in c["segs"]]
        at = "".join(parts).find(q)
        if at < 0:
            continue
        ends = np.cumsum([len(p) for p in parts])
        first, last = (c["segs"][int(np.searchsorted(ends, x, side="right"))] for x in (at, at + len(q) - 1))
        return source(c["doc"], first, last)
    return None


def cite_text(p):
    pages = p["label"] if p["page"] == p["page_end"] else f"{p['label']} to {p['label_end']}"
    pdf = "" if p["label"] == str(p["page"]) else f" (PDF page {p['page']})"
    section = f"section {p['section']}, " if p["section"] else ""
    return f"{p['doc']}, {section}page {pages}{pdf}"


SYSTEM = """You answer questions about aircraft composite manuals using ONLY the numbered passages.
Rules:
- If the passages do not directly answer the question, set found to false and points to []. Do not use outside knowledge. Passages on a similar topic are not an answer.
- Otherwise set found to true and give 1 to 5 short points that together answer the question.
- For each point: quote = one continuous sentence or phrase copied exactly, word for word, from a passage (no "..." and no changes); passage = that passage's number; text = the point in plain words, saying nothing the quote does not say.
- Keep the strength of the manual's wording: "must", "should", "may", "typically" and "generally" must not be swapped or left out. Copy numbers and units exactly.
- Keep technical terms and conditions exactly as written. MO means Maintenance Organization, DAH means Design Approval Holder, NDI means nondestructive inspection. Never guess what another abbreviation means.
- If asked to compare two things, give one point for each."""

SCHEMA = {"type": "object", "required": ["found", "points"], "properties": {
    "found": {"type": "boolean"},
    "points": {"type": "array", "maxItems": 5, "items": {
        "type": "object", "required": ["passage", "quote", "text"], "properties": {
            "passage": {"type": "integer"}, "quote": {"type": "string"}, "text": {"type": "string"}}}}}}


def show(a):
    if not a["found"]:
        print("Not found in these manuals. Closest sections:")
        for c in a["sources"][:3]:
            print("  " + cite_text(c))
    for p in a["points"]:
        print(f"- \"{p['quote']}\"\n    [{cite_text(p)}]" + (f"\n    In plain words: {p['text']}" if p["text"] else ""))
    if a["dropped"]:
        print(f"({a['dropped']} unsupported point(s) removed)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    show(Manual().answer(" ".join(sys.argv[1:])))
