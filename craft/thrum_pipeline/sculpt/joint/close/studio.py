"""The page as a studio: a character through a portrait's own camera and in its own light, in a skin nobody else sees yet, with single parts of the skin's light switched on and off.

Nothing of the live page changes. The skin comes from a folder of one's own, and the shader gets a few dials on its way into the browser. If the shader's text has changed so that a dial
finds no hold, that is said at once.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import signal
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import film

ROOT = Path(__file__).resolve().parents[4]
TOOLS = 16
NUMBERS = {  # numbers that stand in web/lab/skin/shader.js: each becomes a dial, which starts at what stands there
    "dull": r"\*exp\(mix\(\.12,([\d.]+),skinByLight\)\*min\(tall,3\.\)\)",
    "cave": r"diffuseColor\.rgb\*=exp\(([\d.]+)\*skinByLight\*tall\);",
    "gleam": r"skinGleam=mix\(1\.,mix\(([\d.]+),1\.,skinS1\.g\)",
}
PLACES = {  # and dials where no number stands: what is there, the same with the dial (@) in it, and where the dial starts
    "tipx": ("skinPit=h0.y*near*(1.-skinHas);", "skinG.xy+=vec2(@,0.)*n.z;skinPit=h0.y*near*(1.-skinHas);", 0.0),
    "tipy": ("skinPit=h0.y*near*(1.-skinHas);", "skinG.xy+=vec2(0.,@)*n.z;skinPit=h0.y*near*(1.-skinHas);", 0.0),
    "bend": ("clamp((skinFace.w-1.6)*2.5,0.,1.)*skinBend/", "@*skinBend/", 1.0),  # today each skin has a number of its own there; 1 for those this tool was made for
    "slopes": ("*(skinByLight>.5?mine:relief);", "*(skinByLight>.5?mine:relief)*@;", 1.0),
}
DIALS = (*NUMBERS, *PLACES)
OTHERS = {"shine": 1.0, "marks": 1.0, "soft": None, "grain": None, "down": 1.0}  # these the page has itself; down: the fine hair of bare skin


def with_dials(text: str) -> tuple[str, dict[str, float]]:
    """The shader with its dials in it, and where each starts."""
    start = {}

    def lost(name: str, n: int) -> None:
        raise SystemExit(f"the page's shader has changed: the place of the dial '{name}' stands there {n} times. close/studio.py needs the new wording")

    for i, name in enumerate(DIALS):
        if name in NUMBERS:
            found = list(re.finditer(NUMBERS[name], text))
            if len(found) != 1:
                lost(name, len(found))
            start[name], at = float(found[0][1]), found[0].span(1)
            text = f"{text[: at[0]]}skinTry[{i}]{text[at[1] :]}"
        else:
            old, new, start[name] = PLACES[name]
            if text.count(old) != 1:
                lost(name, text.count(old))
            text = text.replace(old, new.replace("@", f"skinTry[{i}]"))
    old = "uniform float skinFairRange,skinRosyRange;"
    if text.count(old) != 1:
        lost("all of them", text.count(old))
    return text.replace(old, f"{old}uniform float skinTry[{TOOLS}];"), start


def with_numbers(text: str, start: dict[str, float]) -> str:
    old = "skinDial:{value:new T.Vector4(0,0,1,person.shine??1)},"
    if text.count(old) != 1:
        raise SystemExit(f"web/lab/skin.js has changed: '{old}' stands there {text.count(old)} times. close/studio.py needs the new wording")
    return text.replace(old, f"{old}skinTry:{{value:{json.dumps([start[k] for k in DIALS] + [0] * (TOOLS - len(DIALS)))}}},")


IMPORT = re.compile(r"""(\bfrom\s*)["']([^"'\n]+)["']""")


def served(text: str):
    """Hands the page this text instead of the file. Where its imports are found, only the page's server knows ("three" stands for a file it makes itself), so they are read off its own version of
    the file. One parameter only: to a handler with two, Playwright gives the request as the second."""
    name = lambda path: re.split(r"[?#]", path)[0].rsplit("/", 1)[-1].removesuffix(".js")

    def hand(route) -> None:
        known = {name(m[2]): m[2] for m in IMPORT.finditer(route.fetch().text())}
        route.fulfill(status=200, content_type="text/javascript", body=IMPORT.sub(lambda m: m[1] + json.dumps(known.get(name(m[2]), m[2])), text))

    return hand


class Studio:
    """with Studio('ciara-v8', skin=folder) as s: s.photograph('face', {'new': {}, 'flat': {'slopes': 0}}, out)"""

    def __init__(self, who: str, skin: Path | None = None, dials: bool = True, high: int = 1600, say=print, patience: int = 900, code: Path | None = None, targets: Path | None = None) -> None:
        """code: a folder with a shader.js and a skin.js that are not on the page yet, and perhaps a lids.js. targets: cameras and lights that are not in the person's own targets.json yet."""
        self.who, self.skin, self.dials, self.high, self.say, self.patience, self.code, self.targets, self.t0 = who, skin, dials, high, say, patience, code, targets, time.monotonic()

    def __enter__(self) -> Studio:
        from playwright.sync_api import sync_playwright

        def late(*_):
            raise TimeoutError("the page took too long")

        signal.signal(signal.SIGALRM, late)
        signal.alarm(self.patience)
        self.play = sync_playwright().start()
        exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        self.browser = self.play.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        p = self.page = self.browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        lab = ROOT / "web/lab"
        shader, loader = ((self.code / "shader.js", self.code / "skin.js") if self.code else (lab / "skin/shader.js", lab / "skin.js"))
        shader, loader, self.start = shader.read_text(), loader.read_text(), {}
        if self.dials:
            shader, self.start = with_dials(shader)
            loader = with_numbers(loader, self.start)
        if self.code and (self.code / "lids.js").is_file():
            p.route("**/lab/eyes/lids.js*", served((self.code / "lids.js").read_text()))
        if self.dials or self.code:
            p.route("**/lab/skin/shader.js*", served(shader))
            p.route("**/lab/skin.js*", served(loader))
        if self.targets:
            p.route(f"**/actors/{self.who}/targets.json*", lambda r: r.fulfill(status=200, content_type="application/json", body=self.targets.read_bytes()))
        if self.skin:
            kind = {".json": "application/json", ".webp": "image/webp"}

            def mine(r) -> None:
                f = self.skin / r.request.url.split("?")[0].rsplit("/", 1)[1]
                r.fulfill(status=200, content_type=kind.get(f.suffix, "application/octet-stream"), body=f.read_bytes()) if f.is_file() else r.fulfill(status=404, body="")

            p.route("**/lab/skin/mine/*", mine)
        p.on("pageerror", lambda e: self.say(f"page: {str(e)[:300]}"))
        port = os.environ.get("PAGE_PORT", "5173")
        p.goto(f"http://127.0.0.1:{port}/lab/beside.html?c={self.who}&photo=face&light=Photograph&high={self.high}&keep=1&book=targets" + ("&skin=mine" if self.skin else ""), wait_until="domcontentloaded")
        p.wait_for_function("document.title.endsWith('beside the photograph')", timeout=self.patience * 1000)
        p.wait_for_function("()=>beside.stage.others.skin?.uniforms", timeout=240_000)
        if missing := self.complete():
            raise SystemExit(f"parts of her are missing on the page: {json.dumps(missing)[:1500]}")
        p.evaluate("()=>{beside.hold(true)}")
        if said := p.evaluate("()=>beside.features.said"):
            raise SystemExit(f"the page's shaders have faults: {json.dumps(said)[:1500]}")
        self.shot = None
        return self

    def __exit__(self, *_) -> None:
        signal.alarm(20)
        self.browser.close()
        self.play.stop()
        signal.alarm(0)

    def complete(self) -> list[str]:
        """Waits until every part of her has loaded, and loads one again that gave up. On a busy machine the eyes sometimes do, and then lids and folds are missing as well."""
        return self.page.evaluate("""async()=>{
          const F=beside.features,all=()=>[...F.list.values()],wait=ms=>new Promise(r=>setTimeout(r,ms))
          for(let i=0;i<240&&all().some(f=>f.state==='waiting'||f.state==='loading');i++)await wait(1000)
          for(let k=0;k<3;k++)for(const f of all().filter(f=>f.state==='broken')){await F.attach(f.topic);await wait(2000)}
          return all().filter(f=>f.state!=='on'&&f.state!=='off'&&f.state!=='missing').map(f=>`${f.topic}: ${f.state}. ${f.note}`)}""")

    def look_through(self, shot: str) -> None:
        if shot != self.shot:
            self.page.evaluate(f"async()=>{{await beside.show('{shot}',{{light:'Photograph'}})}}")
            self.shot = shot

    def take(self) -> np.ndarray:
        url = self.page.evaluate(f"()=>beside.pair({self.high}).ours.toDataURL('image/png')")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))

    def picture(self, shot: str, **dials: float) -> np.ndarray:
        self.look_through(shot)
        v = self.start | OTHERS | dials
        self.page.evaluate(
            """(v)=>{const u=beside.stage.others.skin.uniforms,L=beside.stage.lens;window.was??={soft:L.soft,grain:L.grain,marks:u.skinMarks.value.x};
            if(u.skinTry)u.skinTry.value=v.shader;u.skinDial.value.w=v.shine;u.skinMarks.value.x=v.marks*was.marks;L.soft=v.soft??was.soft;L.grain=v.grain??was.grain;beside.stage.others.hair?.short?.show?.('down',v.down>0);beside.settle(.05)}""",
            {"shader": [v[k] for k in DIALS] + [0] * (TOOLS - len(DIALS)) if self.dials else []} | {k: v[k] for k in OTHERS},
        )
        return self.take()

    def photograph(self, shot: str, settings: dict[str, dict], out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for name, dials in settings.items():
            cv2.imwrite(str(out / f"{shot}_{name}.png"), self.picture(shot, **dials)[..., ::-1])

    def facing(self, shot: str) -> np.ndarray:
        """Which way the skin points at every pixel, as the camera sees it. The page draws it; its film is taken off with the help of a grey of known strength."""
        self.look_through(shot)
        run = lambda text: self.page.evaluate(f"async()=>{{const p=await import('/lab/skin/probe.js');window.off?.();beside.stage.lens.on=false;window.off=p.show('{text}');beside.settle(.05)}}")
        run("vec3(.175)")
        light = lambda im: film.scene(film.linear(im))
        middle = lambda v: float(np.median(v[v.shape[0] // 2 - 20 : v.shape[0] // 2 + 20, v.shape[1] // 2 - 20 : v.shape[1] // 2 + 20]))
        grey = middle(light(self.take()))
        run("(skinN0*.4+.5)*.35")
        n = (light(self.take()) / grey * 0.5 - 0.5) / 0.4
        self.page.evaluate("()=>{window.off?.();window.off=null;beside.stage.lens.on=true;beside.settle(.05)}")
        return n.astype(np.float32)
