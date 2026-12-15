"""Step 3: measure it. Usage: python evaluate.py"""
import json, sys, time
from rag import HERE, Manual

sys.stdout.reconfigure(encoding="utf-8")


def right(q, doc, section):
    """Correct manual, and the expected section or one inside it. With no section listed, the page decides."""
    if not q["sections"]:
        return doc == q["doc"]
    return doc == q["doc"] and any(section == s or section.startswith((s + ".", s + "(")) for s in q["sections"])


m = Manual()
qs = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
real = [q for q in qs if q["doc"]]

print("Retrieval: is a correct section in the top k?")
for mode in ("keyword", "vector", "hybrid"):
    got = [[any(right(q, c["doc"], s["section"]) and s["page"] in q["pages"] for s in c["segs"]) for c in m.search(q["q"], 5, mode)] for q in real]
    print(f"  {mode:8}", "  ".join(
        f"hit@{k} {sum(any(g[:k]) for g in got)}/{len(real)}" for k in (1, 3, 5)))

print("\nAnswers")
rows = []
for q in qs:
    t = time.time(); a = m.answer(q["q"]); a["seconds"] = round(time.time() - t, 1)
    if q["doc"]:
        text = " ".join(p["text"] + " " + p["quote"] for p in a["points"]).lower()
        a["cited_ok"] = any(right(q, p["doc"], p["section"]) and p["page"] in q["pages"] for p in a["points"])
        a["fact_ok"] = all(w.lower() in text for w in q["must_contain"])
        a["pass"] = a["cited_ok"] and a["fact_ok"]
    else:
        a["pass"] = not a["found"]
    rows.append(a)
    print(f"\n{'PASS' if a['pass'] else 'FAIL'} {a['seconds']}s  {q['q']}  (expected {q['doc'] and (q['doc'], q['sections'] or q['pages']) or 'not found'})", flush=True)
    for p in a["points"]:
        print(f"   [{p['doc']} §{p['section']} p.{p['page']}] '{p['quote']}'\n        -> {p['text'] or '(quote only)'}")
    if not a["found"]: print("   Not found. dropped:", a["dropped"])
n = [a["pass"] for a, q in zip(rows, qs) if q["doc"]]
u = [a["pass"] for a, q in zip(rows, qs) if not q["doc"]]
for d in m.docs:
    x = [a["pass"] for a, q in zip(rows, qs) if q["doc"] == d]
    print(f"{d}: {sum(x)}/{len(x)}")
print(f"\nAnswerable: {sum(n)}/{len(n)}   Correctly refused: {sum(u)}/{len(u)}   Median {sorted(a['seconds'] for a in rows)[len(rows)//2]}s")
(HERE / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
