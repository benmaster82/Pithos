"""POST /v1/systemone against --decide: the server (started here, stopped at the end) answers each request as the
command line does, pictures, clips and video frames sent as data URLs, spoken questions as input_audio parts; and it
refuses what it should.
    python tests/test_systemone.py pithos.exe d1-2B.gguf request.json... [--port 8093] [--gpu off|auto]"""
import base64
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

args = sys.argv[1:]
port = int(args[args.index("--port") + 1]) if "--port" in args else 8093
gpu = args[args.index("--gpu") + 1] if "--gpu" in args else "auto"
args = [a for i, a in enumerate(args) if a not in ("--port", "--gpu") and (i == 0 or args[i - 1] not in ("--port", "--gpu"))]
exe, model, requests = args[0], args[1], args[2:]
url = f"http://127.0.0.1:{port}"
failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")


def post(path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def data_url(path):
    kind = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{kind};base64," + base64.b64encode(open(path, "rb").read()).decode()


def close(a, b, tol=1e-6):
    """The same answers: equal, numbers within tol (the server and the command line run the same passes)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol
    return a == b


server = subprocess.Popen([exe, "-m", model, "--server", "--port", str(port), "--gpu", gpu, "--no-cache"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8")
try:
    for _ in range(600):   # up to a minute to load
        try:
            urllib.request.urlopen(url + "/health", timeout=1)
            break
        except Exception:
            time.sleep(0.1)
            if server.poll() is not None:
                sys.exit("the server stopped: " + server.stderr.read())
    for path in requests:
        req = json.load(open(path, encoding="utf-8"))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        cli = subprocess.run([exe, "-m", model, "--gpu", gpu, "--no-cache", "--decide", f.name], capture_output=True, text=True,
                             encoding="utf-8")
        os.unlink(f.name)
        want = json.loads(cli.stdout.splitlines()[0])
        body = dict(req)
        if body.get("images"):
            body["images"] = [data_url(p) for p in body["images"]]
        if body.get("files"):
            body["files"] = [data_url(p) if isinstance(p, str) else dict(p, frames=[data_url(x) for x in p["frames"]])
                             for p in body["files"]]
        body["questions"] = {name: dict(q, instructions={"type": "input_audio", "input_audio": {
            "data": data_url(q["instructions"]["path"]).split(",")[1], "format": "wav"}})
            if isinstance(q.get("instructions"), dict) and "path" in q["instructions"] else q for name, q in req["questions"].items()}
        status, got = post("/v1/systemone", body)
        check(f"{os.path.basename(path)}: status 200", status == 200, json.dumps(got)[:300])
        if status == 200:
            check(f"{os.path.basename(path)}: the command line's answers", close(got["answers"], want["answers"]) and
                  got["usage"] == want["usage"], json.dumps(got)[:300] + " vs " + json.dumps(want)[:300])
    # what the web pages read: /props says a decision model (and pictures when the projector is loaded), /decide is served
    with urllib.request.urlopen(url + "/props", timeout=10) as r:
        props = json.loads(r.read())
    check("/props: decision model", props.get("decision") is True, str(props.get("decision")))
    check("/props: pictures when any request has some", props["modalities"]["vision"] or
          not any(json.load(open(p, encoding="utf-8")).get("images") for p in requests), str(props["modalities"]))
    check("/props: audio when any request has clips", props["modalities"]["audio"] or
          not any(isinstance(f, str) for p in requests for f in json.load(open(p, encoding="utf-8")).get("files") or ()),
          str(props["modalities"]))
    with urllib.request.urlopen(url + "/decide", timeout=10) as r:
        page = r.read().decode("utf-8")
    check("/decide: the page", r.status == 200 and "/v1/systemone" in page)
    # refusals
    status, got = post("/v1/systemone", {"state": "x", "questions": {"q": {"type": "nope", "instructions": "?"}}})
    check("an unknown question type: 400", status == 400, str(got))
    status, got = post("/v1/systemone", {"state": "x", "images": ["C:/Windows/win.ini"], "questions": {"q": {"type": "noul", "instructions": "?"}}})
    check("a file path as a picture: 400", status == 400 and "data URL" in json.dumps(got), str(got))
    status, got = post("/v1/systemone", {"state": "x", "images": ["data:image/png;base64,AAAA"], "questions": {"q": {"type": "noul", "instructions": "?"}}})
    check("a broken picture: 400", status == 400, str(got))
    status, got = post("/v1/systemone", {"state": "x", "questions": {"b": {"type": "box", "instructions": "Where?"}}})
    check("a box without a picture: 400", status == 400 and "exactly one picture" in json.dumps(got), str(got))
    status, got = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    check("chat on a decision model: 400", status == 400, str(got))
    status, got = post("/v1/audio/transcriptions", {})
    check("a transcription on a decision model: 400", status == 400, str(got))
    status, got = post("/v1/systemone", {"state": None, "files": ["data:video/mp4;base64,AAAA"], "questions": {"q": {"type": "noul", "instructions": "?"}}})
    deaf = not props["modalities"]["audio"]   # a model that hears no clips refuses every one as such
    check("a video file: 400", status == 400 and ("no audio" if deaf else "frames") in json.dumps(got), str(got))
    status, got = post("/v1/systemone", {"state": None, "files": [{"type": "video", "frames": ["data:image/png;base64,AAAA"]}],
                                         "questions": {"q": {"type": "noul", "instructions": "?"}}})
    check("a video without its fps: 400", status == 400 and ("fps" if props["modalities"]["vision"] else "vision projector") in json.dumps(got),
          str(got))
    status, got = post("/v1/systemone", {"state": "x", "files": ["C:/Windows/media/tada.wav"], "questions": {"q": {"type": "noul", "instructions": "?"}}})
    check("a file path as a clip: 400", status == 400 and ("no audio" if deaf else "data URL") in json.dumps(got), str(got))
    status, got = post("/v1/systemone", {"state": "x", "questions": {"q": {"type": "noul", "instructions": {"type": "image", "path": "x.png"}}}})
    check("a picture as spoken instructions: 400", status == 400, str(got))
    status, got = post("/v1/systemone", {"state": "x", "set_size": 0, "questions": {"q": {"type": "noul", "instructions": "?"}}})
    check("set_size 0: 400", status == 400, str(got))
finally:
    server.terminate()
    try:
        server.wait(10)
    except subprocess.TimeoutExpired:
        server.kill()
print("ALL OK" if not failed else f"{failed} FAILED")
sys.exit(1 if failed else 0)
