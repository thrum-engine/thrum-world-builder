"""What a person's jaw and lips learn from their films, worked out once and kept in one file, so that no page has to go through every film when it opens.

    python3 workspace/studies/tools/turn.py --gb 3.5 --name mouth -- .venv/bin/python -W ignore -m thrum_pipeline.sculpt.joint.mouth_learn <id> [--try]
    THRUM_OFFLINE=1 python3 thrum_pipeline/sculpt/joint/away.py --page <id> --get web/public/lab/mouth/<id> -- python -W ignore -m thrum_pipeline.sculpt.joint.mouth_learn <id>

The page does the learning itself (`learn` in web/lab/mouth/lips.js and jaw.js), from films.json (mouth_film.py), the expressions in the mouth's own file (mouth_moods.py) and the border
of the red in portrait.json (mouth_edge.py). This opens it with &learn, which makes it do so, and writes what comes out to web/public/lab/mouth/<id>/learned.bin (web/lab/mouth/jaw.js,
`pack`). It has to run after each of those three; the file says which mouth it belongs to, and a page that finds one for another mouth learns by itself and says so.
"""

import argparse
import base64
import os
import time
from pathlib import Path

from .viewer_page import beside

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id", help="the published person")
    a.add_argument("--try", dest="trial", action="store_true", help="the files in web/lab/mouth_try, and into their folder")
    o = a.parse_args()
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
    t, code = time.time(), "/lab/mouth_try/jaw.js" if o.trial else "/lab/mouth/jaw.js"
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 700, "height": 700}, device_scale_factor=1)
        page.goto(f"{beside()}?c={o.id}&light=Photograph&high=256&keep=1&learn{'&mouth=try' if o.trial else ''}&only=motion,skin,mouth,expressions", wait_until="domcontentloaded")
        page.set_default_timeout(900_000)
        got = page.evaluate(
            """async code=>{
              for(let i=0;i<3000;i++){
                const {features,stage}=window.beside??{}
                const broken=['mouth','expressions'].map(k=>features?.list?.get(k)).find(f=>f?.state==='broken')
                if(broken||features?.said?.length){
                  return {said:[...(broken?[broken.note]:[]),...(features?.said??[])].slice(0,3),moments:0}
                }
                if(stage?.others?.mouth?.jaw&&stage.others.expressions)break
                if(i===2999)return {said:['The mouth and expression features did not load.'],moments:0}
                await new Promise(r=>setTimeout(r,200))
              }
              const {pack,mark}=await import(code),M=beside.stage.others.mouth,films=M.data.films??[],said=beside.features.said.slice(0,3)
              const blob=pack(mark(M.data),M,{moments:films.length,films:[...new Set(films.map(f=>f.film))]}),url=await new Promise(r=>{const f=new FileReader();f.onload=()=>r(f.result);f.readAsDataURL(blob)})
              return {said,file:url.slice(url.indexOf(',')+1),moments:films.length,left:M.lips.told}
            }""",
            code,
        )
        b.close()
    if got["said"] or not got["moments"]:
        print("[mouth_learn] the page says", got["said"], "and has", got["moments"], "moments of films")
        return 1
    raw, to = base64.b64decode(got["file"]), ROOT / f"web/public/lab/mouth/{o.id}/{'try/' if o.trial else ''}learned.bin"
    to.with_suffix(".new").write_bytes(raw)
    os.replace(to.with_suffix(".new"), to)
    left = sorted(got["left"].items(), key=lambda q: -q[1])
    print(f"[mouth_learn] {o.id}: {got['moments']} moments of films, {len(raw) / 1e3:.0f} kB, {time.time() - t:.0f} s. The lips' edges still miss their outlines by {left[len(left) // 2][1]:.2f} mm in half of them; most in", ", ".join(f"{k} {v:.1f}" for k, v in left[:4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
