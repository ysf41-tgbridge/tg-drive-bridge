#!/usr/bin/env python3
"""Contact sheet PDF: every candidate thumbnail with term_id + short title, 20 per page, for one-pass human eyeball review."""
import os, sqlite3, sys
from PIL import Image, ImageDraw, ImageFont

OUT = "/tmp/catdata"
CELL_W, CELL_H, COLS = 340, 400, 4
def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()
F, FB = font(16), font(17)

def main(status="new", pdf="/tmp/catdata/contact_sheet.pdf"):
    con = sqlite3.connect(os.path.join(OUT, "staging.db"))
    rows = con.execute("SELECT rowid, term_id, title, local, license FROM cand WHERE status=? ORDER BY term_id, title", (status,)).fetchall()
    print("candidates:", len(rows))
    if not rows: return
    per = COLS * 5
    pages = []
    for pi in range(0, len(rows), per):
        chunk = rows[pi:pi + per]
        sheet = Image.new("RGB", (COLS * CELL_W, 5 * CELL_H), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (rid, tid, title, local, lic) in enumerate(chunk):
            x, y = (i % COLS) * CELL_W, (i // COLS) * CELL_H
            try:
                im = Image.open(local).convert("RGB"); im.thumbnail((CELL_W - 12, CELL_H - 64))
                sheet.paste(im, (x + 6, y + 6))
            except Exception:
                dr.rectangle([x + 6, y + 6, x + CELL_W - 6, y + CELL_H - 64], outline="red", width=3)
            dr.rectangle([x, y, x + CELL_W - 1, y + CELL_H - 1], outline="#888")
            short = title[5:][:46] if title.startswith("File:") else title[:46]
            dr.text((x + 6, y + CELL_H - 54), f"#{rid} [{tid}]", fill="black", font=FB)
            dr.text((x + 6, y + CELL_H - 34), short, fill="#333", font=F)
            dr.text((x + 6, y + CELL_H - 16), lic, fill="#086", font=F)
        pages.append(sheet)
    pages[0].save(pdf, save_all=True, append_images=pages[1:])
    print("wrote", pdf, len(pages), "pages")

if __name__ == "__main__":
    main(*sys.argv[1:])
