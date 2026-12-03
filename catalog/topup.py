#!/usr/bin/env python3
"""Second-pass collector for starved terms with alternate phrasings (Gray captions are Latin; generic searches need broader wording)."""
import sys, os
sys.path.insert(0, "/tmp/br/catalog")
import collect as C
import sqlite3

ALT = {
 "membranous_urethra": ["membranous portion urethra", "urethra male Gray plate", "male urethra section"],
 "spongy_urethra": ["urethra male Gray", "cavernous urethra", "male urethra course"],
 "ext_urethral_sphincter": ["urethral sphincters", "sphincter urethrae muscle", "urethral sphincter female male"],
 "seminal_vesicle": ["seminal vesicles bladder", "male reproductive organs", "vesiculae seminales"],
 "ejaculatory_duct": ["seminal colliculus", "verumontanum", "prostate utricle crest"],
 "bulbourethral_gland": ["Cowper gland", "bulbourethral", "male perineal glands"],
 "perineal_membrane": ["urogenital diaphragm", "deep perineal pouch", "perineal pouches"],
 "male_pelvis_sagittal": ["male pelvis median section", "sagittal male pelvis", "male pelvic cavity"],
 "female_pelvis_sagittal": ["female pelvis median section", "sagittal female pelvis", "female pelvic cavity"],
 "vaginal_vestibule": ["female bladder urethra", "bladder nearby organs female", "female urinary tract"],
 "bladder_innervation": ["innervation urinary bladder", "bladder nerves", "micturition"],
 "pudendal_nerve": ["pudendal nerve", "pudendal", "perineal nerve"],
 "bladder_vessels": ["vesical arteries", "bladder arteries", "vesical venous plexus"],
 "prostate_vessels": ["prostatic plexus", "vesical plexus", "prostate arteries"],
 "internal_pudendal": ["internal pudendal artery", "pudendal artery", "pudendal vessels nerve"],
 "inguinal_nodes": ["inguinal lymph nodes", "superficial inguinal", "lymph nodes groin"],
 "ureterovesical": ["ureter bladder junction", "ureteric orifice", "ureter opening"],
 "male_perineum_muscles": ["male perineum muscles", "perineal muscles male", "urogenital triangle male"],
 "female_perineum_muscles": ["female perineum muscles", "perineal muscles female", "urogenital triangle female"],
 "male_urogenital_region": ["male reproductive system diagram", "male genitourinary", "male bladder prostate"],
 "female_urogenital_region": ["female reproductive urinary", "female genitourinary", "female bladder uterus"],
 "glomerulus": ["renal corpuscle", "glomerulus Bowman", "kidney corpuscle"],
 "renal_artery": ["renal artery kidney", "kidney vessels", "renal vein artery"],
 "urethra_catheterization": ["urethral catheter", "catheterization male", "urethra curves"],
 "puboprostatic_lig": ["puboprostatic", "pubovesical", "bladder ligaments"],
 "prostatic_plexus": ["prostatic venous plexus", "vesical plexus veins", "Santorini plexus"],
 "sacral_plexus_perineum": ["sacral plexus", "pudendal plexus", "sacral nerves"],
 "renal_fascia": ["kidney coverings", "perinephric", "renal fat capsule"],
 "ureter_constrictions": ["ureter constrictions", "ureter narrowing", "ureter kidney stones path"],
 "urethra_constrictions": ["male urethra narrow", "urethra parts male", "urethral lumen"],
 "male_bladder_posterior": ["bladder base male", "rectovesical", "bladder posterior male"],
 "bladder_trigone": ["trigone bladder", "bladder interior", "ureteric orifice trigone"],
 "detrusor": ["detrusor", "bladder muscle wall", "bladder wall layers"],
 "bladder_neck": ["bladder neck", "internal urethral orifice", "bladder outlet"],
 "prostate": ["prostate zones", "prostate lobes", "prostate urethra"],
 "ureter": ["ureter course", "ureter abdomen", "ureters kidneys bladder"],
 "renal_pelvis": ["renal pelvis calyces", "kidney pelvis", "calyces kidney"],
 "external_meatus": ["urethral meatus", "external urethral orifice", "urethral opening"],
 "int_urethral_sphincter": ["bladder neck sphincter", "internal sphincter", "urethral sphincter smooth"],
 "urethra": ["urethra", "urethral canal", "urethra diagram"],
 "female_urethra": ["female urethra", "urethra female", "female urethra meatus"],
 "male_urethra": ["male urethra", "urethra male parts", "urethra male anatomy"],
 "kidney": ["kidney section", "kidney cortex medulla", "kidney structure"],
 "nephron": ["nephron diagram", "nephron tubule", "nephron corpuscle"],
 "urinary_system": ["urinary system", "urinary tract", "urogenital system"],
 "pelvic_diaphragm": ["levator ani", "pelvic floor", "pelvic diaphragm muscles"],
 "perineum": ["perineum", "urogenital triangle", "perineal region"],
 "prostatic_urethra": ["prostatic urethra", "urethral crest", "prostate urethra lumen"],
}

ALT.update({
 "urinary_bladder": ["urinary bladder anatomy", "bladder wall detrusor", "urinary bladder sagittal"],
 "membranous_urethra": ["deep perineal pouch", "urogenital diaphragm male", "perineal membrane urethra", "sphincter urethrae deep pouch"],
 "spongy_urethra": ["bulb of penis urethra", "corpus spongiosum urethra schematic", "male urethra parts diagram"],
 "male_urethra": ["male urethra anatomy plate", "urethra male labeled", "male urethra Gray anatomy"],
 "female_urethra": ["female urethra bladder sagittal", "female urethra meatus diagram", "female urinary bladder urethra"],
 "external_meatus": ["urethral meatus female", "external urethral meatus male", "urethral openings"],
 "int_urethral_sphincter": ["bladder neck smooth muscle", "urethrovesical junction", "bladder outlet sphincter"],
 "ext_urethral_sphincter": ["external urethral sphincter male", "external urethral sphincter female", "sphincter urethrae"],
 "male_pelvis_sagittal": ["male pelvis sagittal diagram", "male pelvic organs lateral", "bladder prostate rectum sagittal"],
 "perineal_membrane": ["perineal membrane", "urogenital diaphragm", "deep perineal space"],
 "pelvic_diaphragm": ["pelvic diaphragm superior view", "levator ani coccygeus", "pelvic floor anatomy"],
 "ejaculatory_duct": ["ejaculatory ducts prostate", "seminal colliculus urethra", "prostate utricle"],
 "ductus_deferens": ["ductus deferens ampulla", "vas deferens bladder", "spermatic cord structures"],
 "prostate_vessels": ["prostatic venous plexus", "vesical venous plexus male", "prostate blood supply"],
 "puboprostatic_lig": ["puboprostatic ligament", "pubovesical ligament female", "bladder support ligaments"],
 "bladder_innervation": ["micturition reflex arc", "bladder parasympathetic sympathetic", "urinary bladder nerve supply diagram"],
 "urethra_catheterization": ["male urethra curves", "catheter urethra anatomy", "urethral catheterization diagram"],
 "renal_pelvis": ["kidney coronal section", "renal sinus calyces", "kidney pelvis ureter"],
 "prostatic_plexus": ["prostatic plexus veins", "vesicoprostatic plexus", "pelvic venous plexus male"],
})

def main():
    con = sqlite3.connect("/tmp/catdata/staging.db")
    import hashlib
    for tid, qs in ALT.items():
        have = con.execute("SELECT COUNT(*) FROM cand WHERE term_id=?", (tid,)).fetchone()[0]
        if have >= 6: continue
        got = 0
        for q in qs:
            if have + got >= 7: break
            for x in C.search(q + " filetype:bitmap", 6) + C.search('incategory:"Gray\'s_Anatomy_plates" ' + q, 6):
                if have + got >= 7: break
                h = hashlib.md5(x["title"].encode()).hexdigest()[:12]
                ext = ".png" if x["thumb"].lower().endswith(".png") else ".jpg"
                loc = os.path.join(C.IMG, h + ext)
                try:
                    if not os.path.exists(loc): open(loc, "wb").write(C.http(x["thumb"]))
                    cur = con.execute("INSERT OR IGNORE INTO cand(term_id,title,thumb,page,license,author,credit,caption,source,local,status) VALUES(?,?,?,?,?,?,?,?,?,?,'new')",
                                (tid, x["title"], x["thumb"], x["page"], x["license"], x["author"], x["credit"], x["caption"], "topup", loc))
                    got += cur.rowcount
                except Exception as e: print("  dl failed", x["title"][:40], str(e)[:40], flush=True)
        con.commit()
        if got: print(f"{tid}: +{got} (total {have+got})", flush=True)
    print("TOTAL:", con.execute("SELECT COUNT(*) FROM cand").fetchone()[0])
if __name__ == "__main__": main()
