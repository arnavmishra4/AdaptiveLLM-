"""Headless-Chrome checks of demo/web/index.html, served from a test copy with a requestAnimationFrame shim."""
import functools
import http.server
import json
import pathlib
import re
import shutil
import subprocess
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "demo" / "web"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
pytestmark = pytest.mark.skipif(not pathlib.Path(CHROME).exists(), reason="Chrome not installed")

# macOS headless Chrome never fires requestAnimationFrame
SHIM = "<script>window.requestAnimationFrame=cb=>setTimeout(()=>cb(performance.now()),16)</script>"
# runs after load: wait for the data to arrive, then run `body` (which may use $ and pick(i))
ACT = """<script>
const $=id=>document.getElementById(id);
(function wait(){ if(!$("ex")||!$("ex").children.length) return setTimeout(wait,50);
  const pick=i=>$("ex").children[i].click();
  %s
})();
</script>"""


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run_page(tmp_path, act="", api="", budget=8000, drop=(), page="index.html"):
    site = tmp_path / "site"
    shutil.copytree(WEB, site, ignore=shutil.ignore_patterns("vercel.json"))
    for name in drop:
        (site / name).unlink()
    html = (site / page).read_text()
    html = html.replace("<head>", "<head>" + SHIM, 1)
    if act:
        html = html.replace("</body>", (ACT % act) + "</body>", 1)
    (site / page).write_text(html)
    (site / "config.js").write_text(f"window.DEMO_API = {json.dumps(api)};\n")
    srv = _serve(functools.partial(_Quiet, directory=str(site)))
    try:
        p = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'prof'}",
             "--window-size=1280,900", f"--virtual-time-budget={budget}", "--enable-logging=stderr", "--v=1",
             "--dump-dom", f"http://127.0.0.1:{srv.server_address[1]}/{page}"],
            capture_output=True, text=True, timeout=90)
    finally:
        srv.shutdown()
    return p.stdout, p.stderr


def test_page_loads_without_errors(tmp_path):
    dom, log = run_page(tmp_path)
    assert "Uncaught" not in log
    assert re.search(r'id="f-n"[^>]*>0*[1-9]\d*<', dom)  # hero board counted at least one prompt
    assert len(re.findall(r'id="ex">(.*?)</div>', dom, re.S)[0].split("<button")) - 1 == 8
    assert "Design mockup" not in dom


def test_page_typed_prompt_without_api(tmp_path):
    dom, log = run_page(tmp_path, 'pick(0); $("q").value="Write a haiku about trains"; $("go").click();')
    assert "Uncaught" not in log
    assert "Live mode isn't connected" in dom
    assert '<article class="lane' not in dom


def test_example_chip_replays_recorded(tmp_path):
    dom, log = run_page(tmp_path, 'pick(0); $("go").click();')
    assert "Uncaught" not in log
    assert len(re.findall(r'<article class="lane', dom)) == 4
    assert "est. at 8 concurrent: $" in dom or "same at any load" in dom
    assert "busy GPU" not in dom
    lanes = dom[dom.index('id="lanes"'):dom.index('id="score"')]
    assert "14 ms (benchmark)" in lanes


EVENTS = [
    {"lane": "pick", "type": "tier", "tier": "medium-eagle"},
    {"lane": "large", "type": "tier", "tier": "large"},
    {"lane": "pick", "type": "waiting"},
    {"lane": "large", "type": "token", "text": "Trains "},
    {"lane": "large", "type": "token", "text": "hum softly."},
    {"lane": "large", "type": "done", "latency_s": 0.6, "ttft_s": 0.2, "tokens_in": None, "tokens": None, "cost": None},
    {"lane": "pick", "type": "token", "text": "Steel rails sing."},
    {"lane": "pick", "type": "done", "latency_s": 3.2, "ttft_s": 1.1, "tokens_in": 20, "tokens": 9, "cost": 0.00123},
    {"type": "end"},
]


def _stub(status=200, events=EVENTS, hits=None):
    class Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _head(self, code, ctype):
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", ctype)
            self.end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST")
            self.send_header("Access-Control-Allow-Headers", "content-type")
            self.end_headers()

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if hits is not None:
                hits.append(self.path)
            if self.path == "/route":
                self._head(200, "application/json")
                self.wfile.write(json.dumps({"pick": "medium-eagle", "probs": {"small": .2, "medium": .7, "large": .1},
                                             "route_ms": 9}).encode())
            elif status != 200:
                self._head(status, "application/json")
                self.wfile.write(json.dumps({"message": "Limit of 5 live runs per day reached, come back tomorrow."}).encode())
            else:
                self._head(200, "text/event-stream")
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
    return _serve(Stub)


def test_live_mode_uses_api(tmp_path):
    stub = _stub()
    try:
        dom, log = run_page(tmp_path, '$("q").value="Write a haiku about trains"; $("go").click();',
                            api=f"http://127.0.0.1:{stub.server_address[1]}")
    finally:
        stub.shutdown()
    assert "Uncaught" not in log
    assert len(re.findall(r'<article class="lane', dom)) == 2
    assert "Medium + EAGLE" in dom and "Steel rails sing." in dom
    assert "$0.00123" in dom
    assert "est. at 8 concurrent: $0.00015" in dom  # self-hosted live lane: cost/8
    lanes = dom[dom.index('id="lanes"'):dom.index('id="score"')]
    assert "9 ms" in lanes and "14 ms" not in lanes  # real route_ms from /route
    stamps = re.findall(r'class="verdict-stamp[^"]*">([^<]+)<', dom)
    assert stamps == ["Not graded live"] * 2


def test_live_mode_rate_limited(tmp_path):
    stub = _stub(status=429)
    try:
        dom, log = run_page(tmp_path, '$("q").value="Write a haiku about trains"; $("go").click();',
                            api=f"http://127.0.0.1:{stub.server_address[1]}")
    finally:
        stub.shutdown()
    assert "Uncaught" not in log
    assert "Limit of 5 live runs per day reached" in dom
    assert 'href="#ex"' in dom and '<article class="lane' not in dom


def test_live_mode_gpu_starting(tmp_path):
    stub = _stub(events=[{"lane": "pick", "type": "tier", "tier": "small"}, {"lane": "large", "type": "tier", "tier": "large"},
                         {"lane": "pick", "type": "waiting"}])  # stream ends while the GPU is still starting
    try:
        # the stream closes right after, so record the first "GPU starting" text seen into the title
        dom, log = run_page(tmp_path, 'new MutationObserver(()=>{const m=document.body.innerText.match(/GPU starting[^\\n]*/);'
                                      ' if(m&&!document.title.startsWith("SAW")) document.title="SAW "+m[0];})'
                                      '.observe(document.body,{subtree:true,childList:true,characterData:true});'
                                      ' $("q").value="Write a haiku about trains"; $("go").click();',
                            api=f"http://127.0.0.1:{stub.server_address[1]}")
    finally:
        stub.shutdown()
    assert "Uncaught" not in log
    assert re.search(r"<title>SAW GPU starting\D*\d+ s", dom)


def _live(tmp_path, stub, prompt_js, extra=""):
    try:
        return run_page(tmp_path, extra + f'$("q").value={prompt_js}; $("go").click();',
                        api=f"http://127.0.0.1:{stub.server_address[1]}")
    finally:
        stub.shutdown()


def test_live_answer_html_is_sanitised(tmp_path):
    bad = '<img src=x onerror="document.title=\'pwned\'"> **bold**'
    ev = [e if e.get("type") != "token" or e["lane"] != "pick" else {**e, "text": bad} for e in EVENTS]
    stub = _stub(events=ev)
    try:  # wait for the CDN copies of marked and DOMPurify so the sanitising path (not the plain-text fallback) runs
        dom, log = run_page(tmp_path, '(function w(){ if(!window.DOMPurify||!window.marked) return setTimeout(w,50);'
                                      ' $("q").value="Write a haiku about trains"; $("go").click(); })();',
                            api=f"http://127.0.0.1:{stub.server_address[1]}")
    finally:
        stub.shutdown()
    assert "Uncaught" not in log
    assert "pwned" not in re.findall(r"<title>([^<]*)", dom)[0]
    lanes = dom[dom.index('id="lanes"'):dom.index('id="score"')]
    assert "<img" not in lanes and "<strong>bold</strong>" in lanes


def test_overlong_prompt_never_reaches_api(tmp_path):
    hits = []
    dom, log = _live(tmp_path, _stub(hits=hits), '"x".repeat(2001)')
    assert "Uncaught" not in log
    assert hits == []
    assert "live runs take up to 2,000" in dom and '<article class="lane' not in dom
    assert 'maxlength="2000"' in dom


def test_missing_data_shows_message(tmp_path):
    dom, log = run_page(tmp_path, drop=["demo.json"])
    assert "Uncaught" not in log
    assert "Couldn't load the benchmark data" in dom


def test_live_numbers_sent_as_strings(tmp_path):
    ev = [{**e, "latency_s": "3.2", "ttft_s": "1.1", "tokens_in": "20", "tokens": "9", "cost": "0.00123"}
          if e.get("type") == "done" and e["lane"] == "pick" else e for e in EVENTS]
    dom, log = _live(tmp_path, _stub(events=ev), '"Write a haiku about trains"')
    assert "Uncaught" not in log
    lanes = dom[dom.index('id="lanes"'):dom.index('id="score"')]
    assert "$0.00123" in lanes and "3.2s" in lanes and "stream ended" not in lanes


def test_results_page_renders_all_strategies(tmp_path):
    dom, log = run_page(tmp_path, page="results.html")
    assert "Uncaught" not in log
    rows = re.findall(r'<div class="trow(?! thead)', dom)
    assert len(rows) == 11  # every strategy in summary.csv
    assert re.search(r'class="acc">\d+%', dom)  # task-type matrix
    assert dom.count('class="row') >= 5  # load-slider ranking
    assert 'aria-current="page"' in dom and 'data-page="results" href="results.html" aria-current' in dom


def test_speed_page_renders_both_races(tmp_path):
    dom, log = run_page(tmp_path, page="speed.html")
    assert "Uncaught" not in log
    assert "<canvas" in dom.split('id="t1"')[1][:200]  # EAGLE pixel panel
    assert len(re.findall(r'class="srow', dom)) == 4  # four models in the speed race
    assert "simulated replay" in dom


def test_static_pages_load_cleanly(tmp_path):
    for page in ("built.html", "work.html"):
        dom, log = run_page(tmp_path / page, page=page)
        assert "Uncaught" not in log, page
        assert f'data-page="{page[:-5]}" href="{page}" aria-current="page"' in dom, page


def test_results_page_missing_data_shows_message(tmp_path):
    dom, log = run_page(tmp_path, page="results.html", drop=["demo.json"])
    assert "Uncaught" not in log
    assert "Couldn't load the benchmark data" in dom
