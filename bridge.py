"""Pull files sent to a Telegram bot (up to 2 GB, via MTProto) and upload them to Google Drive.
Runs once per invocation (scheduled by GitHub Actions)."""
import hashlib, asyncio, os, sys, time, json, re, glob, subprocess, pathlib, requests, shutil
from telethon import TelegramClient

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
BOT_TOKEN = os.environ["TG_BOT_TOKEN"]
G_ENDPOINT_URL = os.environ["G_ENDPOINT_URL"]
G_ENDPOINT_KEY = os.environ["G_ENDPOINT_KEY"]
ALLOWED = {int(x) for x in os.environ["TG_ALLOWED_USER_IDS"].replace(" ","").split(",") if x}
assert ALLOWED, "allowlist must not be empty"
FOLDER_NAME = os.environ.get("DRIVE_FOLDER", "Telegram bridge uploads")
BOT = f"https://api.telegram.org/bot{BOT_TOKEN}"


def log(*a):
    print(*a, flush=True)


def start_session(name, size, mime):
    """Ask the Apps Script web app (owned by the Drive account) to open a Drive resumable upload.
    It returns only the one-file upload URI; no Drive token ever leaves Google."""
    r = requests.post(G_ENDPOINT_URL, json={"k": G_ENDPOINT_KEY, "action": "init", "name": name,
                                            "size": size, "mime": mime}, timeout=90)
    r.raise_for_status()
    loc = r.json().get("location")
    if not loc or not loc.startswith("https://"):
        raise RuntimeError("upload session refused")
    return loc


def upload(path, name, mime="application/octet-stream"):
    size = os.path.getsize(path)
    url = start_session(name, size, mime)
    chunk = 64 * 1024 * 1024
    with open(path, "rb") as f:
        pos = 0
        while pos < size or size == 0:
            data = f.read(chunk)
            end = pos + len(data) - 1
            h = {"Content-Length": str(len(data)),
                 "Content-Range": f"bytes {pos}-{end}/{size}" if size else "bytes */0"}
            for attempt in range(5):
                try:
                    rr = requests.put(url, headers=h, data=data, timeout=600)
                    if rr.status_code in (200, 201, 308):
                        break
                except requests.RequestException as e:
                    log("retry upload", e)
                time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError("upload failed")
            pos += len(data)
            if rr.status_code in (200, 201):
                return rr.json()
            if size == 0:
                break
    raise RuntimeError("upload did not finish")


def pending_files():
    """Read pending bot updates (HTTP, no download) and list file messages."""
    r = requests.get(BOT + "/getUpdates", params={"timeout": 0, "limit": 100}, timeout=60)
    r.raise_for_status()
    ups = r.json()["result"]
    items = []
    for u in ups:
        m = u.get("message")
        if not m:
            continue
        sender = (m.get("from") or {}).get("id")
        if m["chat"].get("type") != "private" or sender not in ALLOWED or m["chat"]["id"] not in ALLOWED:
            log("ignored message from non-allowlisted sender")
            continue
        kind = None
        for k in ("document", "video", "audio", "voice", "video_note", "photo", "animation"):
            if k in m:
                kind = k
        if kind:
            items.append({"update_id": u["update_id"], "chat_id": m["chat"]["id"],
                          "msg_id": m["message_id"], "kind": kind})
    last = ups[-1]["update_id"] if ups else None
    return items, last


AUDIO_EXT = (".m4a", ".mp3", ".ogg", ".oga", ".opus", ".wav", ".aac", ".flac", ".mp4", ".m4b", ".webm", ".mkv", ".amr")
TRIGGER = re.compile(r"(تفريغ|transcri|#t\b|#تفريغ)", re.I)


def transcribe_mode(cap):
    """caption keywords pick the output: حرفي=verbatim, أسئلة=questions, مذكرة/طبي=notes, none=all three"""
    c = cap.lower()
    if "حرفي" in c or "verbatim" in c: return "verbatim"
    if "أسئلة" in c or "اسئلة" in c or "questions" in c: return "questions"
    if "مذكرة" in c or "طبي" in c or "notes" in c: return "notes"
    return "all"


def wants_transcribe(msg, name):
    ext = os.path.splitext(name)[1].lower()
    is_audio = (msg.file and (msg.file.mime_type or "").startswith(("audio/", "video/"))) or ext in AUDIO_EXT or bool(getattr(msg, "voice", None))
    cap = msg.message or ""
    return is_audio and (os.environ.get("TRANSCRIBE_ALL") == "1" or bool(TRIGGER.search(cap))), cap


def say(chat_id, text):
    try:
        requests.post(BOT + "/sendMessage", data={"chat_id": chat_id, "text": text}, timeout=60)
    except requests.RequestException as e:
        log("say failed", e)


def send_pdf(chat_id, path, caption):
    for _ in range(3):
        try:
            with open(path, "rb") as f:
                r = requests.post(BOT + "/sendDocument", data={"chat_id": chat_id, "caption": caption}, files={"document": f}, timeout=300)
            if r.ok: return True
        except requests.RequestException as e:
            log("send retry", e)
        time.sleep(5)
    return False


def tg(method, **data):
    try:
        r = requests.post(BOT + "/" + method, data=data, timeout=60)
        return r.json().get("result") if r.ok else None
    except requests.RequestException as e:
        log(method, "failed", e); return None


STAGES = ["تجهيز الصوت", "التفريغ والتحليل", "تنظيم المحتوى", "تجهيز الملف"]


def bar(n):
    n = max(0, min(4, n)); return "▰" * (n * 3) + "▱" * (12 - n * 3) + f" {n * 25}%"


class Progress:
    def __init__(self, chat_id):
        self.chat_id, self.last = chat_id, None
        m = tg("sendMessage", chat_id=chat_id, text="جاري التجهيز\n" + bar(0))
        self.mid = (m or {}).get("message_id")

    def update(self, n, label):
        txt = "جاري التجهيز\n" + bar(n) + "\n" + "\n".join(("✅ " if i < n else ("⏳ " if i == n else "▫️ ")) + st for i, st in enumerate(STAGES)) + (f"\n{label}" if label else "")
        if self.mid and txt != self.last:
            tg("editMessageText", chat_id=self.chat_id, message_id=self.mid, text=txt); self.last = txt

    def done(self, text):
        if self.mid: tg("editMessageText", chat_id=self.chat_id, message_id=self.mid, text=text)


def run_lecture(args, chat_id, env):
    """runs lecture.py, mirrors its STAGE lines into the progress message; returns exit code"""
    prog = Progress(chat_id)
    p = subprocess.Popen([sys.executable, "lecture.py"] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        m = re.match(r"STAGE (\d) \S+\s*(.*)", line.strip())
        if m: prog.update(int(m.group(1)) - 1, m.group(2))
    p.wait()
    prog.done("تم. الملفات وصلت." if p.returncode == 0 else ("وقفت مؤقتا عند الحد المجاني اليومي." if p.returncode == 75 else "حصلت مشكلة."))
    return p.returncode


def run_transcribe(path, name, chat_id, msg_id, mode):
    """returns 'done' | 'paused' | 'failed'. Output PDFs are uploaded to Drive and sent back in the chat."""
    out = os.path.join("tout", str(msg_id)); os.makedirs(out, exist_ok=True)
    title = os.path.splitext(name)[0]
    # the work dir holds the original-named audio so the title is the lecture name
    src = os.path.join(out, name); 
    if os.path.abspath(src) != os.path.abspath(path): os.replace(path, src); path = src
    env = dict(os.environ); env["TSTATE"] = "tstate"
    extra = ["--nofigs"] if os.environ.get("IMAGES") == "0" else []
    rc = run_lecture([path, out, "--mode", mode, "--title", title] + extra, chat_id, env)
    if rc == 75:
        return "paused"
    if rc != 0:
        return "failed"
    pdfs = sorted(glob.glob(os.path.join(out, "*.pdf")))
    labels = {"verbatim": "التفريغ الحرفي", "notes": "المذكرة", "questions": "الأسئلة المهمة", "pictures": "صور المحاضرة"}
    ok = True
    for f in pdfs:
        kind = next((k for k in labels if f.endswith("." + k + ".pdf")), "notes")
        upload(f, os.path.basename(f), "application/pdf")
        ok = send_pdf(chat_id, f, f"{labels[kind]} - {title}") and ok
    return "done" if ok else "failed"


def run_pictures(name, chat_id):
    """pictures for a lecture typed by name (no audio)"""
    out = os.path.join("tout", "pics_" + hashlib.md5(name.encode()).hexdigest()[:8]); os.makedirs(out, exist_ok=True)
    env = dict(os.environ); env["TSTATE"] = "tstate"
    rc = run_lecture(["-", out, "--topic", name, "--title", name], chat_id, env)
    if rc == 3: say(chat_id, "ملقيتش صور مناسبة للاسم ده. جرب اسم تاني أو بالإنجليزي."); return 0
    if rc != 0: say(chat_id, "حصلت مشكلة في جلب الصور."); return 1
    f = os.path.join(out, "pictures.pdf")
    return 0 if send_pdf(chat_id, f, f"صور على المحاضرة - {name}") else 1


def queue_add(chat_id, msg_id, mode):
    os.makedirs("queue", exist_ok=True)
    json.dump({"chat_id": chat_id, "msg_id": msg_id, "mode": mode}, open(f"queue/{msg_id}.json", "w"))


def queue_items():
    items = []
    for f in sorted(glob.glob("queue/*.json")):
        d = json.load(open(f)); items.append({"update_id": None, "chat_id": d["chat_id"], "msg_id": d["msg_id"], "kind": "resume", "mode": d.get("mode", "all")})
    return items


def ack(update_id):
    requests.get(BOT + "/getUpdates", params={"offset": update_id + 1, "timeout": 0}, timeout=60)


def dispatched_items():
    if os.environ.get("RESUME") == "1":
        return queue_items(), None
    c, m = os.environ.get("CHAT_ID", "").strip(), os.environ.get("MSG_ID", "").strip()
    if os.environ.get("ACTION") == "pictures" and c and os.environ.get("NAME", "").strip():
        return [{"update_id": None, "chat_id": int(c), "kind": "pictures", "name": os.environ["NAME"].strip()[:120]}], None
    if os.environ.get("ACTION") == "fetch":      # grab the newest pending document, copy to artifact, then process it normally (no ack change)
        return [{"update_id": None, "chat_id": None, "msg_id": None, "kind": "fetch", "action": "fetch"}], None
    if c and m:
        return [{"update_id": None, "chat_id": int(c), "msg_id": int(m), "kind": "dispatch", "action": os.environ.get("ACTION", "file"), "mode": os.environ.get("MODE", "")}], None
    return None


async def main():
    if os.environ.get("ACTION") == "visiontest":   # CI smoke test for the figure gate's vision providers; no Telegram work
        import lecture
        lecture.vision_selftest()
        return 0
    d = dispatched_items()
    items, last = d if d else pending_files()
    log(f"{len(items)} file message(s) pending")
    if not items:
        if last is not None:
            ack(last)
        return 0
    client = TelegramClient("bridge_session", API_ID, API_HASH)
    await client.start(bot_token=BOT_TOKEN)
    fails = 0
    os.makedirs("dl", exist_ok=True)
    for it in items:
        try:
            if it["kind"] == "pictures":
                fails += run_pictures(it["name"], it["chat_id"]); continue
            if it["kind"] == "fetch":
                cid = 8445952884; tgt = None
                ms = await client.get_messages(cid, ids=list(range(2022, 2100)))
                for mm in ms:
                    if mm and mm.media and mm.file and (mm.file.ext or "").lower() == ".pdf" and mm.sender_id in ALLOWED:
                        tgt = {"chat_id": cid, "msg_id": mm.id}
                if not tgt:
                    log("fetch: no pdf found in ids 2022-2099"); fails += 1; continue
                it.update(chat_id=tgt["chat_id"], msg_id=tgt["msg_id"])
                log("fetch target msg", tgt["msg_id"])
            msg = await client.get_messages(it["chat_id"], ids=it["msg_id"])
            if not msg or not msg.media:
                alt = await client.get_messages(None, ids=it["msg_id"])
                if alt and getattr(alt, "chat_id", None) == it["chat_id"]:
                    msg = alt
            if msg and msg.sender_id not in ALLOWED:
                log("skip: sender not allowlisted")
                continue
            if not msg or not msg.media:
                log("message not found via MTProto", it["msg_id"])
                fails += 1
                continue
            name = (msg.file.name if msg.file and msg.file.name else None) or \
                   f"telegram_{it['msg_id']}{(msg.file.ext if msg.file and msg.file.ext else '')}"
            log("downloading file", msg.file.size if msg.file else "?")
            t0 = time.time()
            path = await client.download_media(msg, file=os.path.join("dl", f"{it['msg_id']}_{name}"))
            log(f"downloaded in {time.time()-t0:.0f}s, {os.path.getsize(path)} bytes")
            if it.get("action") == "fetch":      # lab artifact copy for the operator; no Telegram send
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                shutil.copy2(path, os.path.join(out, name))
                continue
            if it.get("action") == "lab":      # test run: no Telegram messages, no Drive upload; PDFs stay in tout/ for the workflow artifact
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                src = os.path.join(out, name); os.replace(path, src)
                env = dict(os.environ); env["TSTATE"] = "tstate"
                args = [sys.executable, "lecture.py", src, out, "--mode", it.get("mode") or "all", "--title", os.path.splitext(name)[0]]
                if os.path.exists("lab_transcript.txt"): args += ["--transcript", "lab_transcript.txt"]   # pinned test fixture: iterate notes/questions on a stable transcript
                rc = subprocess.run(args, env=env).returncode
                log("lab result", rc); fails += (rc not in (0, 75))
                for f in sorted(glob.glob(os.path.join(out, "*.pdf")) + glob.glob(os.path.join(out, "*.transcript.txt"))):   # to Drive only (account 41), for review in the Gemini app; nothing goes to Telegram
                    try: upload(f, "LAB_" + os.path.basename(f), "application/pdf" if f.endswith(".pdf") else "text/plain")
                    except Exception as e: log("lab upload failed", e)
                continue
            go, cap = wants_transcribe(msg, name)
            if it["kind"] == "resume": go, cap = True, "mode:" + it.get("mode", "all")
            if it.get("action") == "transcribe": go = True      # button pressed in the chat
            mime = msg.file.mime_type if msg.file and msg.file.mime_type else "application/octet-stream"
            if it["kind"] != "resume" and it.get("action") != "transcribe":
                res = upload(path, name, mime)
                log("uploaded to Drive, size", res.get("size"))
            if go:
                mode = it["mode"] if it["kind"] == "resume" else (it["mode"] if it.get("mode") else transcribe_mode(cap))
                r = run_transcribe(path, name, it["chat_id"], it["msg_id"], mode)
                log("transcribe result:", r)
                if r == "paused":
                    queue_add(it["chat_id"], it["msg_id"], mode)
                    say(it["chat_id"], "وصلت للحد المجاني اليومي. اللي اتعمل محفوظ وهكمل لوحدي بعد التجديد من غير ما تبعت تاني.")
                elif r == "done":
                    qf = f"queue/{it['msg_id']}.json"
                    if os.path.exists(qf): os.remove(qf)
                else:
                    fails += 1
                    say(it["chat_id"], "حصلت مشكلة في التفريغ وهحاول تاني تلقائيا.")
            if os.path.exists(path): os.remove(path)
        except Exception as e:
            fails += 1
            log("FAILED", it["msg_id"], type(e).__name__, e)
    await client.disconnect()
    if fails == 0:
        if last is not None:
            ack(last)
    else:
        log("some files failed; updates left unacknowledged for retry")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
