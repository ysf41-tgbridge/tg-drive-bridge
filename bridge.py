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
    if r.status_code >= 400 or "json" not in (r.headers.get("content-type") or "").lower():
        log("drive endpoint reply:", r.status_code, r.headers.get("content-type"), re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))[:240])   # diagnostics only: this is Google's reply, never our key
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
    """Read pending bot updates (HTTP, no download): file messages to process, button taps to serve."""
    r = requests.get(BOT + "/getUpdates", params={"timeout": 0, "limit": 100}, timeout=60)
    r.raise_for_status()
    ups = r.json()["result"]
    items, cbs = [], []
    for u in ups:
        cq = u.get("callback_query")
        if cq and (cq.get("data") or "").startswith("g|"):
            cbs.append(cq)
            continue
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
    return items, cbs, last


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


def pdf_words(f):
    try:
        t = subprocess.run(["pdftotext", f, "-"], capture_output=True, text=True, timeout=60).stdout
        return len(t.split())
    except Exception: return 0


def pdf_images(f):
    try:
        out = subprocess.run(["pdfimages", "-list", f], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        return max(0, len(out) - 2)
    except Exception: return 0


def audio_secs(path):
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        return int(float(r.stdout.strip()))
    except Exception: return 0


def flow_caption(kind, secs, f, title=""):
    """captions copied word for word from @flowaubot's finished messages"""
    mm = f"{secs // 60:02d}:{secs % 60:02d}" if secs else "--:--"
    if kind == "notes":
        n = pdf_words(f); img = "مفعّلة ✅" if os.environ.get("IMAGES") != "0" else "مقفولة ❌"
        return (f"✅ المذكرة جاهزة!\n\n⏱️ مدة التسجيل: {mm} دقيقة\n📝 الكلمات: {n:,}\n🖼️ الصور: {img}\n\n📄 في المذكرة:\n"
                "• ترتيب واضح (فصل ← موضوع ← موضوع فرعي).\n• جداول للمقارنات والتصنيفات.\n• صناديق MCQ POINT و IMPORTANT جنب المعلومة.")
    if kind == "verbatim":
        return f"✅ التفريغ الحرفي جاهز!\n\n⏱️ مدة التسجيل: {mm}\n📝 الكلمات: {pdf_words(f):,}"
    if kind == "questions":
        return "📑 الأسئلة المهمة اللي الدكتور ركّز عليها"
    if kind == "pictures":
        return f"🖼️ {title} — {pdf_images(f)} صورة"
    return KIND_LABEL.get(kind, kind)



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


KINDS = [("notes", "تفريغ طبي 📝"), ("verbatim", "تفريغ حرفي 📖"), ("questions", "أسئلة ❓"), ("pictures", "صور المحاضرة 🖼")]
KIND_LABEL = dict(KINDS)


def stash_pdfs(msg_id, pdfs):
    """keep the run's PDFs in the cached state dir so button taps (this run or a later one) serve them instantly"""
    d = os.path.join("tstate", "out", str(msg_id)); os.makedirs(d, exist_ok=True)
    for f in pdfs:
        kind = next((k for k, _ in KINDS if f.endswith("." + k + ".pdf")), None)
        if kind: shutil.copy2(f, os.path.join(d, kind + ".pdf"))


def stashed(msg_id, kind):
    p = os.path.join("tstate", "out", str(msg_id), kind + ".pdf")
    return p if os.path.exists(p) else None


def send_keyboard(chat_id, msg_id, title, kinds):
    """the Flow-style picker: one message, one button per generated output; the tap comes back as a callback_query"""
    kb = [[{"text": KIND_LABEL[k], "callback_data": f"g|{k}|{msg_id}"} for k in kinds[i:i + 2]] for i in range(0, len(kinds), 2)]
    m = tg("sendMessage", chat_id=chat_id, text=f"خلص التفريغ ✅\n{title}\nاختار اللي عايز تستلمه:", reply_markup=json.dumps({"inline_keyboard": kb}))
    return bool(m)


def serve_cb(cq):
    """answer one button tap: send the stashed PDF, or say it is gone. Returns True if it was one of ours."""
    d = (cq.get("data") or "").split("|")
    if len(d) != 3 or d[0] != "g":
        return False
    _, kind, mid = d
    sender = (cq.get("from") or {}).get("id")
    if sender not in ALLOWED:
        return False
    p = stashed(mid, kind)
    tg("answerCallbackQuery", callback_query_id=cq["id"], text="" if p else "الملف ده مش متاح عندي دلوقتي. ابعت التسجيل تاني وهجهزهولك.")
    if p:
        chat = ((cq.get("message") or {}).get("chat") or {}).get("id") or sender
        send_pdf(chat, p, KIND_LABEL.get(kind, kind))
    return True


def poll_callbacks(deadline, floor):
    """watch for button taps until the deadline; serve them live. Never acks past an unprocessed file message."""
    seen = set()
    while time.time() < deadline:
        try:
            ups = requests.get(BOT + "/getUpdates", params={"timeout": 0, "limit": 100}, timeout=60).json().get("result", [])
        except Exception:
            time.sleep(5); continue
        blocked = False
        for u in ups:
            uid = u["update_id"]
            if uid <= floor or uid in seen: continue
            seen.add(uid)
            cq = u.get("callback_query")
            if cq and serve_cb(cq):
                if not blocked: floor = uid
            elif u.get("message"):
                blocked = True   # a new file we will not process in this run: leave it (and everything after it) unacked
        if not blocked:
            try: requests.get(BOT + "/getUpdates", params={"offset": floor + 1, "timeout": 0}, timeout=60)
            except Exception: pass
        time.sleep(4)
    return floor


def tg(method, **data):
    try:
        r = requests.post(BOT + "/" + method, data=data, timeout=60)
        return r.json().get("result") if r.ok else None
    except requests.RequestException as e:
        log(method, "failed", e); return None


USTAGES = ["🎧 تجهيز الصوت", "🧹 تنقية وتحسين الصوت", "✍️ التفريغ والتحليل", "🧠 تنظيم المحتوى", "📄 تجهيز الملف"]   # exact @flowaubot stages (seen live Dec 5)
W0, W1, W2, W3 = 10, 20, 65, 85   # stage weight boundaries (Fable 4.3: download 10, audio 10, transcribe 45, content 20, pdf+delivery 15)


def bar(pct):
    pct = max(0, min(100, pct)); n = int(round(pct / 100 * 12)); return "▰" * n + "▱" * (12 - n) + f" {pct:.0f}%"


def jobstate(chat_id, msg_id, status, stage=0, pct=0):
    """Fable 3.2/3.3: durable per-job state record; tstate is cached between runs, so a crashed run's stage survives and a completed job is never reprocessed."""
    try:
        os.makedirs(os.path.join("tstate", "jobs"), exist_ok=True)
        rec = {"job_id": f"{chat_id}_{msg_id}", "status": status, "stage": stage, "pct": round(pct, 1),
               "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "worker": os.environ.get("GITHUB_RUN_ID", "")}
        json.dump(rec, open(os.path.join("tstate", "jobs", f"{msg_id}.json"), "w"))
        log("job", rec["job_id"], status, f"stage={stage}", f"pct={rec['pct']}")
    except Exception as e: log("jobstate failed", e)


def job_completed(msg_id):
    try:
        return json.load(open(os.path.join("tstate", "jobs", f"{msg_id}.json"))).get("status") == "completed"
    except Exception: return False


class Progress:
    """exact clone of the @flowaubot progress message: one message, edited in place, deleted when the file is sent"""
    def __init__(self, chat_id):
        self.chat_id, self.last, self.t0 = chat_id, None, time.time()
        self.stage, self.pct, self.tedit, self.k = 0, 0, 0.0, 0
        self.mid = None
        try: pre = int(os.environ.get("PROG_ID") or 0)
        except ValueError: pre = 0
        if pre:   # the Apps Script front end already posted the 0% message right after the tap (like Flow, ~2 s): adopt and edit it
            self.mid, self.last = pre, self._text(0, 0)
        else: self._render(0, 0)

    def _text(self, n, pct):
        dots = " •" * (1 + self.k % 3)
        return "⏳ جاري التجهيز" + dots + "\n" + bar(pct) + "\n" + "\n".join(("✅ " if i < n else ("🔄 " if i == n else "⬜ ")) + st for i, st in enumerate(USTAGES)) + "\n⏱️ المحاضرات الطويلة بتاخد شوية وقت، هيوصلك الملف أول ما يخلص."

    def _render(self, n, pct):
        txt = self._text(n, pct)
        if self.mid is None:
            m = tg("sendMessage", chat_id=self.chat_id, text=txt); self.mid = (m or {}).get("message_id"); self.last = txt
        elif txt != self.last:
            tg("editMessageText", chat_id=self.chat_id, message_id=self.mid, text=txt); self.last = txt

    def update(self, n, pct, label=""):
        self.stage, self.pct = n, pct
        now = time.time()
        if self.last is not None and not (pct - (getattr(self, "last_pct", 0) or 0) >= 3 or now - self.tedit >= 8 or getattr(self, "last_stage", None) != n): return
        self.last_stage, self.last_pct, self.tedit = n, pct, now
        self.k += 1
        self._render(n, pct)

    def done(self, text, ok=True):
        if not self.mid: return
        if ok: tg("deleteMessage", chat_id=self.chat_id, message_id=self.mid)   # Flow leaves no progress message behind after the file arrives
        else: tg("editMessageText", chat_id=self.chat_id, message_id=self.mid, text=text)


def run_lecture(args, chat_id, env, msg_id=None):
    """runs lecture.py, mirrors its STAGE lines into the progress message and the job record; returns exit code"""
    prog = Progress(chat_id)
    def mirror(nstage, label):
        m2 = re.match(r"(\d+)/(\d+)$", label or "")
        if nstage == 1: n, pct = 1, W0 + (W1 - W0) * 0.5
        elif nstage == 2 and "transcribe" in (label or ""):   # STAGE 2 transcribe i/n
            i, tot = (int(m2.group(1)), int(m2.group(2))) if m2 else (0, 1)
            n, pct = 2, W1 + (W2 - W1) * (i / max(tot, 1)); label = f"التفريغ: {i} من {tot} جزء"
        elif nstage == 2: n, pct = 3, W2   # reconcile
        elif nstage == 3: n, pct = 3, W2 + (W3 - W2) * 0.5   # organise
        else: n, pct = 4, W3 + (100 - W3) * 0.5
        prog.update(n, pct, "" if nstage != 2 or not m2 else label)
        if msg_id: jobstate(chat_id, msg_id, "processing", n, pct)
    p = subprocess.Popen([sys.executable, "lecture.py"] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        m = re.match(r"STAGE (\d) (\S+)\s*(.*)", line.strip())
        if m: mirror(int(m.group(1)), (m.group(2) + " " + m.group(3)).strip())
    p.wait()
    prog.done("وقفت مؤقتا عند الحد المجاني اليومي. اللي اتعمل محفوظ وهكمل لوحدي." if p.returncode == 75 else "حصلت مشكلة.", ok=(p.returncode == 0))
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
    jobstate(chat_id, msg_id, "transcribing", 1, W0)
    rc = run_lecture([path, out, "--mode", mode, "--title", title] + extra, chat_id, env, msg_id)
    if rc == 75:
        jobstate(chat_id, msg_id, "paused")
        return "paused"
    if rc != 0:
        jobstate(chat_id, msg_id, "failed_retryable")
        return "failed"
    jobstate(chat_id, msg_id, "delivering", 4, W3)
    pdfs = sorted(glob.glob(os.path.join(out, "*.pdf")))
    ok = True
    for f in pdfs:   # Drive backup of everything, always
        try: upload(f, os.path.basename(f), "application/pdf")
        except Exception as e: log("drive upload failed", e); ok = False
    stash_pdfs(msg_id, pdfs)
    kinds = [k for k, _ in KINDS if any(f.endswith("." + k + ".pdf") for f in pdfs)]
    want = [mode] if mode in ("notes", "verbatim", "questions") else [k for k in kinds if k != "pictures"]   # Flow: the tapped button gives its one file
    secs = audio_secs(path)
    for k in want:
        fp = next((f for f in pdfs if f.endswith("." + k + ".pdf")), None)
        if fp: ok = send_pdf(chat_id, fp, flow_caption(k, secs, fp, title)) and ok
        else: ok = False
    jobstate(chat_id, msg_id, "completed" if ok else "failed_retryable", 5, 100 if ok else W3)
    return "done" if ok else "failed"


def run_pictures(name, chat_id):
    """pictures for a lecture typed by name (no audio)"""
    out = os.path.join("tout", "pics_" + hashlib.md5(name.encode()).hexdigest()[:8]); os.makedirs(out, exist_ok=True)
    env = dict(os.environ); env["TSTATE"] = "tstate"
    rc = run_lecture(["-", out, "--topic", name, "--title", name], chat_id, env)
    if rc == 3: say(chat_id, "ملقيتش صور مناسبة للاسم ده. جرب اسم تاني أو بالإنجليزي."); return 0
    if rc != 0: say(chat_id, "حصلت مشكلة في جلب الصور."); return 1
    f = os.path.join(out, "pictures.pdf")
    return 0 if send_pdf(chat_id, f, flow_caption("pictures", 0, f, name)) else 1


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
    if os.environ.get("ACTION") == "serve" and c and m:   # Apps Script webhook forwarded a button tap: serve the stashed PDF, no getUpdates needed
        return [{"update_id": None, "chat_id": int(c), "msg_id": int(m), "kind": "serve", "serve_kind": os.environ.get("KIND", "")}], None
    if c and m:
        return [{"update_id": None, "chat_id": int(c), "msg_id": int(m), "kind": "dispatch", "action": os.environ.get("ACTION", "file"), "mode": os.environ.get("MODE", "")}], None
    return None   # dispatched_items() -> (items, last); callbacks come from the poll path only


async def main():
    if os.environ.get("ACTION") == "visiontest":   # CI smoke test for the figure gate's vision providers; no Telegram work
        import lecture
        lecture.vision_selftest()
        return 0
    d = dispatched_items()
    if d:
        items, cbs, last = d[0], [], d[1]
    else:
        items, cbs, last = pending_files()
    for cq in cbs:   # late taps from earlier runs: serve from the stash before doing new work
        serve_cb(cq)
    log(f"{len(items)} file message(s) pending, {len(cbs)} button tap(s)")
    if not items:
        if last is not None:
            ack(last)
        return 0
    client = TelegramClient("bridge_session", API_ID, API_HASH)
    await client.start(bot_token=BOT_TOKEN)
    fails = 0; sent_kb = False
    os.makedirs("dl", exist_ok=True)
    for it in items:
        try:
            if it["kind"] == "pictures":
                fails += run_pictures(it["name"], it["chat_id"]); continue
            if it["kind"] == "serve":   # button tap forwarded by the webhook: answer from the stash
                sk = it.get("serve_kind", "")
                p = stashed(str(it["msg_id"]), sk)
                if p: ok2 = send_pdf(it["chat_id"], p, KIND_LABEL.get(sk, sk)); fails += (0 if ok2 else 1)
                else: say(it["chat_id"], "الملف ده مش متاح عندي دلوقتي. ابعت التسجيل تاني وهجهزهولك.")
                continue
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
            if it.get("action") not in ("lab", "fetch", "transcribe", "asrtest", "asrprobe", "asrfull", "repairlab", "gemlab", "ctlab", "restorelab", "steplab") and job_completed(it["msg_id"]):
                log("job already completed, skipping (idempotent re-delivery)", it["msg_id"])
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
            RETIRED_ASR = {"asrprobe", "asrfull", "ctlab", "lv3lab", "fulllab", "steplab", "gemlab", "gemlab2", "gemlab3", "chunk_sweep"}
            if it.get("action") in RETIRED_ASR:   # Cohere open weights is the only ASR engine; these lab arms ran Whisper or another engine
                log("refused retired ASR action (Cohere only, no Whisper):", it.get("action")); continue
            if it.get("action") == "asrprobe":      # lab-only audio probe (Groq whisper only), no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "asrprobe.py", path, out], env=dict(os.environ)).returncode
                log("asrprobe result", rc); fails += (rc != 0); continue
            if it.get("action") == "asrfull":      # lab-only full transcript stage (arm F), no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "asrfull.py", path, out], env=dict(os.environ)).returncode
                log("asrfull result", rc); fails += (rc != 0); continue
            if it.get("action") == "gemlab":      # lab-only Gemini transcription-model trial, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "gemlab.py", path, out], env=dict(os.environ)).returncode
                log("gemlab result", rc); fails += (rc != 0); continue
            if it.get("action") == "ctlab":      # lab-only self-hosted Egyptian code-switching whisper (faster-whisper int8, CPU), free
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "ctlab.py", path, out], env=dict(os.environ)).returncode
                log("ctlab result", rc); fails += (rc != 0); continue
            if it.get("action") == "autogloss":      # lab-only automatic per-lecture glossary + restoration
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "autogloss.py", path, out], env=dict(os.environ)).returncode
                log("autogloss result", rc); fails += (rc != 0); continue
            if it.get("action") == "arabspell":      # lab-only LLM detection of Arabic-spelled English terms
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "arabspell.py", path, out], env=dict(os.environ)).returncode
                log("arabspell result", rc); fails += (rc != 0); continue
            if it.get("action") == "lv3lab":      # lab-only stock large-v3 faster-whisper timing/accuracy on the runner
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "lv3lab.py", path, out], env=dict(os.environ)).returncode
                log("lv3lab result", rc); fails += (rc != 0); continue
            if it.get("action") == "fullctx":      # lab-only whole-transcript Gemini repair edits
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "fullctx.py", path, out], env=dict(os.environ)).returncode
                log("fullctx result", rc); fails += (rc != 0); continue
            if it.get("action") == "autogloss2":      # lab-only bigger auto glossary, wikipedia+mesh validation
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "autogloss2.py", path, out], env=dict(os.environ)).returncode
                log("autogloss2 result", rc); fails += (rc != 0); continue
            if it.get("action") == "driveprobe":      # tiny upload to check the Drive endpoint
                p = os.path.join("tout", "probe.txt"); os.makedirs("tout", exist_ok=True); open(p, "w").write("probe")
                try: upload(p, "LAB_driveprobe.txt", "text/plain"); log("driveprobe ok")
                except Exception as e: log("driveprobe failed", str(e)[:200])
                continue
            if it.get("action") == "arfixlab":      # lab-only Arabic repair layers on the pinned v3 transcript
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "arfixlab.py", path, out], env=dict(os.environ)).returncode
                log("arfixlab result", rc); fails += (rc != 0); continue
            if it.get("action") == "fulllab":      # lab-only full-lecture self-hosted whisper (Egyptian fine-tune + stock large-v3), no keys, no Telegram
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "fulllab.py", path, out], env=dict(os.environ)).returncode
                log("fulllab result", rc); fails += (rc != 0); continue
            if it.get("action") == "gemlab2":      # lab-only Gemini transcribe, VAD-chunked at silences, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "gemlab2.py", path, out], env=dict(os.environ)).returncode
                log("gemlab2 result", rc); fails += (rc != 0); continue
            if it.get("action") == "proofl":      # lab-only Gemini text proofreading with gates, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "proofl.py", path, out], env=dict(os.environ)).returncode
                log("proofl result", rc); fails += (rc != 0); continue
            if it.get("action") == "gemlab3":      # lab-only Gemini transcribe with injected glossary, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "gemlab3.py", path, out], env=dict(os.environ)).returncode
                log("gemlab3 result", rc); fails += (rc != 0); continue
            if it.get("action") == "restorelab":      # lab-only glossary restoration (Groq text selector), no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "restorelab.py", path, out], env=dict(os.environ)).returncode
                log("restorelab result", rc); fails += (rc != 0); continue
            if it.get("action") == "steplab":      # lab-only three-slice Groq whisper arms, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "steplab.py", path, out], env=dict(os.environ)).returncode
                log("steplab result", rc); fails += (rc != 0); continue
            if it.get("action") == "repairlab":      # lab-only glossary repair on the pinned T1 transcript
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "repairlab.py", path, out], env=dict(os.environ)).returncode
                log("repairlab result", rc); fails += (rc != 0); continue
            if it.get("action") == "asrtest":      # lab-only API probe, no Telegram, no Drive
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                rc = subprocess.run([sys.executable, "asrtest.py", path, out], env=dict(os.environ)).returncode
                log("asrtest result", rc); fails += (rc != 0); continue
            if it.get("action") == "lab":      # test run: no Telegram messages, no Drive upload; PDFs stay in tout/ for the workflow artifact
                out = os.path.join("tout", "lab"); os.makedirs(out, exist_ok=True)
                src = os.path.join(out, name); os.replace(path, src)
                env = dict(os.environ); env["TSTATE"] = "tstate"
                args = [sys.executable, "lecture.py", src, out, "--mode", it.get("mode") or "all", "--title", os.path.splitext(name)[0]]
                if os.environ.get("PIN_V3") in ("1", "b") and os.path.exists("lab_v3final.txt"): args += ["--transcript", ("lab_v3b.txt" if os.environ.get("PIN_V3") == "b" else "lab_v3final.txt")]   # re-render outputs from the reviewed v3 transcript (no audio)
                elif os.path.exists("lab_transcript.txt") and not (os.environ.get("OVERLAP_S") or "").strip() and os.environ.get("NO_FIXTURE") != "1": args += ["--transcript", "lab_transcript.txt"]   # pinned test fixture: iterate notes/questions on a stable transcript; skipped when an overlap is requested so the full transcription path (cut+transcribe+seam merge+reconcile) is really exercised
                if (it.get("mode") or "") in ("notes", "questions"): args += ["--nofigs"]   # stage 3 labs: text only, no figure search
                rc = subprocess.run(args, env=env).returncode
                log("lab result", rc); fails += (rc not in (0, 75))
                for f in ([] if os.environ.get("LAB_DRIVE") != "1" else sorted(glob.glob(os.path.join(out, "*.pdf")) + glob.glob(os.path.join(out, "*.transcript.txt")))):   # dedupe (Dec 5: 14 duplicate LAB_ uploads): lab files stay in the workflow artifact; Drive only when LAB_DRIVE=1. to Drive only (account 41), for review in the Gemini app; nothing goes to Telegram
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
                if it.get("action") in ("file", ""): say(it["chat_id"], "✅ اتحفظ في درايف: " + name)
            if go:
                mode = it["mode"] if it["kind"] == "resume" else (it["mode"] if it.get("mode") else transcribe_mode(cap))
                r = run_transcribe(path, name, it["chat_id"], it["msg_id"], mode)
                if r == "done": sent_kb = True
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
    if sent_kb: log("keyboard sent; taps arrive as webhook serve dispatches (no waiting window needed)")
    if fails == 0:
        if last is not None:
            ack(last)
    else:
        log("some files failed; updates left unacknowledged for retry")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
