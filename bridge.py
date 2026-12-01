"""Pull files sent to a Telegram bot (up to 2 GB, via MTProto) and upload them to Google Drive.
Runs once per invocation (scheduled by GitHub Actions)."""
import asyncio, os, sys, time, json, requests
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


def gtoken():
    # Apps Script web app (owned by the Drive account) hands out a short-lived Drive access token.
    r = requests.get(G_ENDPOINT_URL, params={"k": G_ENDPOINT_KEY}, timeout=60)
    r.raise_for_status()
    t = r.text.strip()
    if t == "denied" or len(t) < 20:
        raise RuntimeError("token endpoint refused")
    return t


def hdr():
    return {"Authorization": "Bearer " + gtoken()}


def find_or_create_folder():
    q = f"name = '{FOLDER_NAME}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    r = requests.get("https://www.googleapis.com/drive/v3/files", headers=hdr(),
                     params={"q": q, "fields": "files(id,name)"}, timeout=60)
    r.raise_for_status()
    files = r.json().get("files", [])
    if files:
        return files[0]["id"]
    r = requests.post("https://www.googleapis.com/drive/v3/files", headers=hdr(),
                      json={"name": FOLDER_NAME, "mimeType": "application/vnd.google-apps.folder"}, timeout=60)
    r.raise_for_status()
    return r.json()["id"]


def upload(path, name, folder_id, mime="application/octet-stream"):
    size = os.path.getsize(path)
    r = requests.post(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,name,size",
        headers={**hdr(), "X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(size),
                 "Content-Type": "application/json; charset=UTF-8"},
        json={"name": name, "parents": [folder_id]}, timeout=60)
    r.raise_for_status()
    url = r.headers["Location"]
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


def ack(update_id):
    requests.get(BOT + "/getUpdates", params={"offset": update_id + 1, "timeout": 0}, timeout=60)


def dispatched_items():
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
    folder = find_or_create_folder()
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
            res = upload(path, name, folder, msg.file.mime_type if msg.file and msg.file.mime_type else "application/octet-stream")
            log("uploaded to Drive, size", res.get("size"))
            os.remove(path)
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
