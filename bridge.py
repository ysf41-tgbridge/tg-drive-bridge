"""Pull files sent to a Telegram bot (up to 2 GB, via MTProto) and upload them to Google Drive.
Runs once per invocation (scheduled by GitHub Actions)."""
import asyncio, os, sys, time, json, re, glob, subprocess, pathlib, requests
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


def run_transcribe(path, name, chat_id, msg_id, mode):
    """returns 'done' | 'paused' | 'failed'. Output PDFs are uploaded to Drive and sent back in the chat."""
    out = os.path.join("tout", str(msg_id)); os.makedirs(out, exist_ok=True)
    title = os.path.splitext(name)[0]
    # the work dir holds the original-named audio so the title is the lecture name
    src = os.path.join(out, name); 
    if os.path.abspath(src) != os.path.abspath(path): os.replace(path, src); path = src
    env = dict(os.environ); env["TSTATE"] = "tstate"
    p = subprocess.run([sys.executable, "lecture.py", path, out, "--mode", mode, "--title", title], env=env)
    if p.returncode == 75:
        return "paused"
    if p.returncode != 0:
        return "failed"
    pdfs = sorted(glob.glob(os.path.join(out, "*.pdf")))
    labels = {"verbatim": "التفريغ الحرفي", "notes": "المذكرة", "questions": "الأسئلة المهمة"}
    ok = True
    for f in pdfs:
        kind = next((k for k in labels if f.endswith("." + k + ".pdf")), "notes")
        upload(f, os.path.basename(f), "application/pdf")
        ok = send_pdf(chat_id, f, f"{labels[kind]} - {title}") and ok
    return "done" if ok else "failed"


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
    if c and m:
        return [{"update_id": None, "chat_id": int(c), "msg_id": int(m), "kind": "dispatch"}], None
    return None


async def main():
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
            go, cap = wants_transcribe(msg, name)
            if it["kind"] == "resume": go, cap = True, "mode:" + it.get("mode", "all")
            mime = msg.file.mime_type if msg.file and msg.file.mime_type else "application/octet-stream"
            if it["kind"] != "resume":
                res = upload(path, name, mime)
                log("uploaded to Drive, size", res.get("size"))
            if go:
                mode = it["mode"] if it["kind"] == "resume" else transcribe_mode(cap)
                if it["kind"] != "resume":
                    say(it["chat_id"], "وصل الريكورد وبدأت التفريغ. هبعتلك الملفات هنا أول ما تخلص.")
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
