"""
Phase 7, Point 26: minimal demo UI.

Ask a question, get an answer with citations, see off-syllabus refusals, and
generate a quiz for a chapter -- the four things the plan asks the demo to show.

    python src/app.py                    # stub backend, for UI work

First launch can take ~3 minutes: importing sentence-transformers pulls in
torch, and on a cold filesystem cache (OneDrive-synced path) that dominates.
Subsequent launches are ~10 s. It is not hung.
    python src/app.py --backend qwen2-vl # real model (~40 s per answer on CPU)
    python src/app.py --port 8000

Built on Flask because it is already installed; gradio/streamlit would each add a
large dependency for a four-screen demo.

THE ACCURACY BANNER IS NOT DECORATION
-------------------------------------
Measured accuracy on the 39-item gold set is **44%**, and the model-rater scores
put clarity (3.65) well above factual correctness (2.85) -- it writes fluently and
is often wrong. A demo that presented these answers in clean typography with a
citation underneath would be actively misleading: the citation makes a wrong
answer look sourced, and the fluency makes it look checked. So every answer is
shown with its measured reliability, its retrieval distance, and its route, and
the page says plainly that answers must be verified against the textbook.

This is the same principle as the stub banner in `report.py`: an artifact should
disclose its own reliability, because it will be read outside the conversation
that produced it.
"""

import argparse
import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEASURED_ACCURACY = "44%"          # 17/39 correct, read against gold answers
MEASURED_NOTE = "text 43% · diagram 44% · true/false items 4 of 7 wrong"

app = Flask(__name__)
STATE = {"answerer": None, "backend_name": "stub", "chapters": []}


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>NCERT Class 6 Science Tutor — demo</title>
<style>
 body{font:16px/1.55 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
 h1{font-size:1.35rem;margin-bottom:.2rem} h2{font-size:1.05rem;margin-top:2rem}
 .warn{background:#fff4e5;border:1px solid #f0c48a;border-radius:6px;padding:.8rem 1rem;margin:1rem 0;font-size:.92rem}
 .warn b{color:#8a4b00}
 input[type=text],select{width:100%;padding:.6rem;font-size:1rem;border:1px solid #ccc;border-radius:6px}
 button{margin-top:.6rem;padding:.55rem 1.1rem;font-size:1rem;border:0;border-radius:6px;background:#20558a;color:#fff;cursor:pointer}
 button:disabled{background:#9bb0c4;cursor:wait}
 .answer{border:1px solid #ddd;border-left:4px solid #20558a;border-radius:6px;padding:.9rem 1rem;margin-top:1rem;background:#fafbfc}
 .refused{border-left-color:#b3261e;background:#fdf3f2}
 .meta{font-size:.82rem;color:#555;margin-top:.7rem;font-family:ui-monospace,monospace}
 .cites{font-size:.86rem;color:#333;margin-top:.6rem}
 .cites li{margin:.15rem 0}
 img.fig{max-width:100%;border:1px solid #ddd;border-radius:6px;margin-top:.7rem}
 .item{border:1px solid #e2e2e2;border-radius:6px;padding:.7rem .9rem;margin:.6rem 0}
 .item .q{font-weight:600} .item .a{color:#1c6b3c;margin-top:.3rem}
 .opt{margin:.1rem 0 .1rem 1rem;font-size:.94rem}
 .tag{display:inline-block;font-size:.72rem;background:#eef2f6;border-radius:3px;padding:.1rem .4rem;margin-right:.3rem}
</style></head><body>
<h1>NCERT Class 6 Science Tutor</h1>
<div style="color:#666;font-size:.9rem">Chapters 1–12 · retrieval-augmented · backend: <b>__BACKEND__</b></div>

<div class="warn">
<b>Answers are measured at __ACC__ accuracy</b> on a 39-question gold set
(__NOTE__). This model writes fluently and is frequently wrong — a citation below
an answer means <em>where it looked</em>, not that the answer is right.
<b>Verify everything against the textbook.</b> This is a research demo, not a
teaching tool.
</div>

<h2>Ask a question</h2>
<input type="text" id="q" placeholder="e.g. What materials are attracted by a magnet?" autofocus>
<button id="ask">Ask</button>
<span id="wait" style="display:none;font-size:.85rem;color:#666"> thinking… (up to a minute on CPU)</span>
<div id="out"></div>

<h2>Generate a quiz</h2>
<select id="ch"></select>
<button id="gen">Generate</button>
<span id="qwait" style="display:none;font-size:.85rem;color:#666"> generating… (slow on CPU)</span>
<div id="quiz"></div>

<script>
const $=i=>document.getElementById(i);
fetch('/api/chapters').then(r=>r.json()).then(d=>{
  $('ch').innerHTML=d.chapters.map(c=>`<option value="${c[0]}">Chapter ${c[0]} — ${c[1]}</option>`).join('');
});
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
$('ask').onclick=async()=>{
  const q=$('q').value.trim(); if(!q)return;
  $('ask').disabled=true;$('wait').style.display='inline';$('out').innerHTML='';
  try{
    const r=await(await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q})})).json();
    let h=`<div class="answer${r.refused?' refused':''}">`;
    h+=`<div>${esc(r.answer).replace(/\\n/g,'<br>')}</div>`;
    if(r.image_url) h+=`<img class="fig" src="${r.image_url}" alt="figure shown to the model">`;
    if(r.citations&&r.citations.length)
      h+=`<div class="cites"><b>Where it looked:</b><ul>${r.citations.map(c=>`<li>${esc(c)}</li>`).join('')}</ul></div>`;
    h+=`<div class="meta">route=${r.route} · by=${r.routed_by}`;
    if(r.best_distance!=null) h+=` · distance=${r.best_distance.toFixed(3)}`;
    h+=` · ${r.seconds}s</div></div>`;
    $('out').innerHTML=h;
  }catch(e){$('out').innerHTML=`<div class="answer refused">Request failed: ${esc(String(e))}</div>`;}
  $('ask').disabled=false;$('wait').style.display='none';
};
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')$('ask').click();});
$('gen').onclick=async()=>{
  $('gen').disabled=true;$('qwait').style.display='inline';$('quiz').innerHTML='';
  try{
    const r=await(await fetch('/api/quiz',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({chapter:parseInt($('ch').value)})})).json();
    if(!r.items.length){$('quiz').innerHTML='<div class="answer">'+
      esc(r.note||'No usable items were produced. Malformed questions are dropped rather than shown.')+
      ` (${r.dropped} rejected)</div>`;}
    else $('quiz').innerHTML=r.items.map(i=>{
      let h=`<div class="item"><span class="tag">${i.kind}</span><span class="tag">${i.difficulty}</span>`;
      h+=`<div class="q">${esc(i.question)}</div>`;
      if(i.options&&i.options.length) h+=i.options.map((o,n)=>
        `<div class="opt">${'ABCD'[n]}) ${esc(o)}${o===i.answer?' ✔':''}</div>`).join('');
      else h+=`<div class="a">${esc(i.answer)}</div>`;
      h+=`<div class="meta">${esc(i.source_citation)}</div></div>`;
      return h;}).join('')+`<div class="meta">${r.dropped} item(s) dropped as malformed</div>`;
  }catch(e){$('quiz').innerHTML=`<div class="answer refused">Request failed: ${esc(String(e))}</div>`;}
  $('gen').disabled=false;$('qwait').style.display='none';
};
</script></body></html>"""


@app.route("/")
def index():
    return (PAGE.replace("__BACKEND__", STATE["backend_name"])
                .replace("__ACC__", MEASURED_ACCURACY)
                .replace("__NOTE__", MEASURED_NOTE))


@app.route("/api/chapters")
def chapters():
    return jsonify({"chapters": STATE["chapters"]})


@app.route("/api/ask", methods=["POST"])
def ask():
    import time
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify({"answer": "Please type a question.", "route": "none",
                        "routed_by": "-", "refused": True, "citations": [],
                        "seconds": 0}), 400

    started = time.time()
    result = STATE["answerer"].answer(question, k=4)
    # The figure is served through a route rather than embedded, so the demo
    # shows exactly the image the model was given -- not a lookalike.
    image_url = (f"/figure/{result.image_used}" if result.image_used else None)
    return jsonify({
        "answer": result.answer,
        "route": result.route,
        "routed_by": result.routed_by,
        "refused": result.refused,
        "citations": result.citations,
        "image_url": image_url,
        "best_distance": (result.scope.best_distance if result.scope else None),
        "seconds": round(time.time() - started, 1),
    })


@app.route("/figure/<path:relpath>")
def figure(relpath):
    """Serve an extracted figure. Restricted to the images directory so a crafted
    path cannot read arbitrary files."""
    base = (PROJECT_ROOT / "data" / "extracted_images").resolve()
    target = (PROJECT_ROOT / relpath.replace("\\", "/")).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return "forbidden", 403
    if not target.exists():
        return "not found", 404
    return send_from_directory(target.parent, target.name)


@app.route("/api/quiz", methods=["POST"])
def quiz():
    from quiz import QuizGenerator, _bucket
    chapter = (request.get_json(silent=True) or {}).get("chapter", 1)
    generator = QuizGenerator(backend=STATE["answerer"].backend,
                              retriever=STATE["answerer"].retriever, seed=7)
    items, failures = generator.generate(chapter, n_mcq=2, n_short=1,
                                         n_flashcards=1, n_diagram=1, verbose=False)
    # The stub backend cannot produce quiz items -- its output has no parseable
    # QUESTION/CORRECT fields, so option validation rejects every one. That is
    # the validator working, not a fault, but "0 items" looks like a bug unless
    # the page says which it is.
    note = None
    if not items and STATE["backend_name"] == "stub":
        note = ("The stub backend produces no parseable quiz items, so all were "
                "rejected by validation. Restart with --backend qwen2-vl to "
                "generate real questions.")
    return jsonify({"items": [i.to_dict() for i in items],
                    "dropped": len(failures), "note": note})


def main():
    parser = argparse.ArgumentParser(description="Demo UI (Phase 7, point 26).")
    parser.add_argument("--backend", default="stub",
                        help="stub (instant) | qwen2-vl | gpt-4o-mini")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    from answer import BACKENDS, Answerer
    from guardrail import covered_chapters

    print(f"loading backend '{args.backend}' ...")
    answerer = Answerer(backend=BACKENDS[args.backend]())
    STATE["answerer"] = answerer
    STATE["backend_name"] = args.backend
    STATE["chapters"] = covered_chapters(answerer.retriever)
    print(f"ready: {len(STATE['chapters'])} chapters indexed")
    print(f"open http://{args.host}:{args.port}/")

    # Single-threaded on purpose: one local model cannot serve concurrent
    # requests, and threading would only queue them behind an unclear UI.
    app.run(host=args.host, port=args.port, threaded=False, debug=False)


if __name__ == "__main__":
    main()
