"""Local web page for the manual assistant. Usage: python app.py, then open http://127.0.0.1:5055"""
import io, os, socket, sys
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, UnidentifiedImageError
from highlight import mark
from rag import HERE, Manual
from vision import SIGNS, guide, look

PORT = int(os.environ.get("PORT", 5055))
DOWN = "The AI model is not running. Open the Ollama app, then try again."

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
manual = Manual()


@app.get("/")
def home():
    return send_file(HERE / "page.html")


@app.get("/docs")
def docs():
    return jsonify({name: d["title"] for name, d in manual.docs.items()})


@app.get("/manual/<name>.pdf")
def pdf(name):
    if name not in manual.docs:
        abort(404)
    path = HERE.parent / manual.docs[name]["file"]
    if not path.exists():                          # e.g. the 107 MB airframe handbook is not in the repository
        return (f"<p style='font:15px system-ui;padding:24px'>The file <b>{path.name}</b> is not in the project folder, "
                "so this page cannot be shown. See README.md for where to download it.</p>"), 404
    quote, page = request.args.get("quote", "")[:3000], request.args.get("p", 1, int)
    if quote:
        try:
            marked, _ = mark(path, quote, page, request.args.get("end", page, int))
            if marked:
                return send_file(io.BytesIO(marked), "application/pdf", download_name=f"{name}.pdf")
        except Exception as e:                     # the page without a highlight is still useful
            app.logger.warning("Could not highlight %s page %s: %s", name, page, e)
    return send_file(path)


@app.post("/ask")
def ask():
    q = str((request.get_json(silent=True) or {}).get("question", "")).strip()[:500]
    if not q:
        return jsonify(error="Type a question first."), 400
    try:
        return jsonify(manual.answer(q))
    except OSError:
        return jsonify(error=DOWN), 503


@app.post("/look")
def look_at():
    f = request.files.get("picture")
    if not f:
        return jsonify(error="Choose a picture first."), 400
    data = f.read()
    try:
        return jsonify(look(data, request.form.get("kind") == "heat"))
    except (UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error="That file is not a picture I can open. Use JPG, PNG or TIFF."), 400
    except ValueError:
        return jsonify(error="The picture could not be read clearly. Try again or use a closer picture."), 502
    except OSError:
        return jsonify(error=DOWN), 503


@app.post("/guide")
def guide_for():
    signs = [s for s in (request.get_json(silent=True) or {}).get("signs", []) if s in SIGNS]
    if not signs:
        return jsonify(error="Tick at least one sign of damage."), 400
    try:
        return jsonify(guide(manual, signs))
    except OSError:
        return jsonify(error=DOWN), 503


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="That picture is over 25 MB. Use a smaller one."), 413


if __name__ == "__main__":
    # Windows lets two programs share a port, and the older one would keep answering.
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"The assistant is already open at http://127.0.0.1:{PORT}. Close its other window first, then start again.")
    print(f"Manual assistant: http://127.0.0.1:{PORT}  (keep this window open)")
    app.run("127.0.0.1", PORT, threaded=True)
