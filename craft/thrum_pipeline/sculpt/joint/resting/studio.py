"""The page as a studio for forms of 2 to 10 mm: a character through a portrait's own camera and in its own light, wearing broad heights that nobody else sees yet, with all skin tipped a little
wherever it is asked how light answers. close/studio.py does the same for pores. Three things differ: `wear` puts heights on without loading the page again, `tip` leans the skin along the
layout and not along the picture, and `layout` says which place of the layout every pixel shows, lids included.

Nothing of the live page changes: its shader and its loader get a few words more on their way into the browser."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import signal
from pathlib import Path

import numpy as np
from PIL import Image

from .. import film

ROOT = Path(__file__).resolve().parents[4]
SIDE = 2048  # texels a side of the heights' map, which covers the first quarter of the layout, as many as every layer of the skin's maps has
STEEP = 0.5  # the steepest slope the map can hold
DEEP = 0.5  # and the most light, as a natural logarithm, that a fold can lose
WANDERS = 1.35  # light that has wandered .7 mm in the skin sees forms of 4 to 8 mm as well, and the light map knows nothing of them: so much more do they shade than what comes out right where it went in
# How the heights are laid on the page. They lean what the lamps and the room see of the skin, as the finest lines do, but they are never faded, because a smile line is seen from a step away;
# and the skin's own colour does not count, because in her portraits a fold is grey beside the skin and not orange. A fold also loses light because its walls hide each other, all colours alike;
# on the side of a face that looks at the lamp that is nearly all there is to see of it. tbn: the layout's directions on the skin; its second points up the layout.
# The lines with nt, ns and reflect(-V,skinN1) stay as they are: mouth/red.js puts the lips' roundness in there, and says nothing if it does not find them.
SHADER = (
    ("skinN0=nonPerturbedNormal;skinN1=normal;", f"""skinN0=nonPerturbedNormal;skinN1=normal;skinPlain=normal;
{{vec2 q=vSkinUv*2.,qx=dFdx(q),qy=dFdy(q),s=restTip.xy;float deep=restDim;
if(max(q.x,q.y)<1.){{vec3 r=(textureGrad(skinPigment,vec3(q,restTip.w),qx,qy).rgb*255.-128.)/127.*restTip.z;s+=r.xy*{STEEP:.3f};deep+=r.z*{DEEP:.3f};}}
skinRest=tbn[0]*s.x+tbn[1]*s.y;skinN1=normalize(normal-skinRest);diffuseColor.rgb*=exp(deep);skinGloss*=exp(deep);}}"""),
    ("skinP=vec3(0.),skinNear=", "skinP=vec3(0.),skinRest=vec3(0.),skinPlain,skinNear="),
    ("uniform float skinShut;", "uniform vec4 restTip;uniform float restDim;uniform float skinShut;"),
    ("na=normalize(skinN1-1.*skinG),nb=normalize(mix(skinN0,skinN1,.7)-.4*skinG)", f"na=normalize(skinN1-{WANDERS - 1:.2f}*skinRest-1.*skinG),nb=normalize(mix(skinN0,skinN1,.7)-{WANDERS - 0.7:.2f}*skinRest-.4*skinG)"),
    ("skinSmooth+=L.color*(skinA*skinFall(dot(skinN1,l))+skinB*skinFall(dot(normalize(mix(skinN0,skinN1,.7)),l)))*into;",
     "skinSmooth+=L.color*(skinA*skinFall(dot(skinPlain,l))+skinB*skinFall(dot(normalize(mix(skinN0,skinPlain,.7)),l)))*into;"),
    ("  vec3 far=wide*(skinWrap+soft)*root;", f"""  #ifdef ENVMAP_TYPE_CUBE_UV
    vec3 leant=(skinA+skinB)*soft*(clamp(skinSphere(normalize(skinN1-{WANDERS - 1:.2f}*skinRest))/max(plain,vec3(1e-5)),.5,1.6)-clamp(skinSphere(skinPlain)/max(plain,vec3(1e-5)),.5,1.6));near+=leant;fine+=leant*root*nook;
  #endif
  vec3 far=wide*(skinWrap+soft)*root;"""),
)  # fmt: skip
EMPTY = "(window.restMap??=new Uint8Array(4*person.size**2).fill(128))"
LOADER = (
    ("[pigmentBlob,faceBlob,marksBlob].filter(Boolean)", f"[pigmentBlob,faceBlob,marksBlob,{EMPTY}].filter(Boolean)"),
    ("skinDial:{value:new T.Vector4(0,0,1,1)},", "restTip:{value:new T.Vector4(0,0,1,pigment.image.depth-1)},restDim:{value:0},skinDial:{value:new T.Vector4(0,0,1,1)},"),
)
# Once the page has the heights itself, all that is left to do here is to give it room for them where a person has none yet.
ROOM = (
    ("marksBlob,restBlob].filter(Boolean)", f"marksBlob,restBlob??{EMPTY}].filter(Boolean)"),
    ("restTip:{value:new T.Vector4(0,0,restBlob?1:0,restBlob?pigment.image.depth-1:0)}", "restTip:{value:new T.Vector4(0,0,1,pigment.image.depth-1)}"),
)


def layer(slopes: np.ndarray, light: np.ndarray) -> np.ndarray:
    """What the page reads. slopes: along the layout to the right and up it; light: what a fold loses of it, as a natural logarithm."""
    v = np.full((*light.shape, 4), 255, np.uint8)
    v[..., :3] = np.clip(np.rint(128 + np.dstack([slopes / STEEP, light / DEEP]) * 127), 1, 255)
    return v


def worded(text: str, changes: tuple, what: str) -> str:
    for old, new in changes:
        if old not in text:
            raise SystemExit(f"{what} has changed: '{old}' is gone. resting/studio.py needs the new wording")
        text = text.replace(old, new, 1)  # of what stands in several shaders, the picture's comes first
    return text


def served(text: str):
    """In place of the file itself. The page's server would have told the browser where it finds three.js."""

    def answer(route) -> None:
        found = re.search(r"""from\s*["'](/[^"']*three[^"']*)["']""", route.fetch().text()) if re.search(r"from\s*'three'", text) else None
        route.fulfill(status=200, content_type="text/javascript", body=re.sub(r"from\s*'three'", f"from '{found[1]}'", text) if found else text)

    return answer


class Studio:
    """with Studio('ciara-v8') as s: s.look('face'); s.take()"""

    def __init__(self, who: str, skin: Path | None = None, lab: Path | None = None, high: int = 2400, first: str = "face", say=print, patience: int = 900) -> None:
        """skin: a folder with a skin that is not live yet. lab: a folder with files of web/lab that are not live yet, found by their names."""
        self.who, self.skin, self.lab, self.high, self.first, self.say, self.patience, self.shot, self.grey = who, skin, lab, high, first, say, patience, None, None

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
        for name in ("skin/shader.js", "skin.js", "eyes/lids.js"):
            mine = self.lab / Path(name).name if self.lab else None
            text = (mine if mine and mine.is_file() else ROOT / "web/lab" / name).read_text()
            if name != "eyes/lids.js":
                has = "skinRest" in text or "restBlob" in text
                text = worded(text, () if has and "shader" in name else ROOM if has else SHADER if "shader" in name else LOADER, name)
            p.route(f"**/lab/{name}*", served(text))
        if self.skin:
            kind = {".json": "application/json", ".webp": "image/webp"}

            def mine(r) -> None:
                f = self.skin / r.request.url.split("?")[0].rsplit("/", 1)[1]
                r.fulfill(status=200, content_type=kind.get(f.suffix, "application/octet-stream"), body=f.read_bytes()) if f.is_file() else r.fulfill(status=404, body="")

            p.route("**/lab/skin/mine/*", mine)
        p.on("pageerror", lambda e: self.say(f"page: {str(e)[:300]}"))
        p.on("console", lambda m: self.say(f"page: {m.text[:300]} {m.location.get('url', '')[-80:]}") if m.type == "error" else None)
        port = os.environ.get("PAGE_PORT", "5173")
        p.goto(f"http://127.0.0.1:{port}/lab/beside.html?c={self.who}&photo={self.first}&light=Photograph&high={self.high}&keep=1&book=targets" + ("&skin=mine" if self.skin else ""), wait_until="domcontentloaded")
        p.wait_for_function("document.title.endsWith('beside the photograph')", timeout=self.patience * 1000)
        p.wait_for_function("()=>beside.stage.others.skin?.uniforms?.restTip", timeout=240_000)
        p.evaluate("()=>{beside.hold(true);beside.stage.lens.grain=0}")
        if said := p.evaluate("()=>beside.features.said"):
            raise SystemExit(f"the page's shaders have faults: {json.dumps(said)[:1500]}")
        return self

    def __exit__(self, *_) -> None:
        signal.alarm(20)
        self.browser.close()
        self.play.stop()
        signal.alarm(0)

    def shaved(self, on: bool = True) -> None:
        """Without the fine hair of bare skin, which hides from many a pixel what place it shows."""
        self.page.evaluate("(on)=>{const {hair,skin}=beside.stage.others;if(!hair?.short)return;hair.short.show('down',!on);skin.uniforms.skinMore.value.w=0;beside.settle(.05)}", on)

    def look(self, shot: str, light: str = "Photograph") -> None:
        if (shot, light) != self.shot:
            self.page.evaluate(f"async()=>{{await beside.show('{shot}',{{light:'{light}'}})}}")
            self.shot = shot, light

    def take(self, which: str = "ours") -> np.ndarray:
        url = self.page.evaluate(f"()=>beside.pair({self.high}).{which}.toDataURL('image/png')")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))

    def tip(self, x: float = 0.0, y: float = 0.0, dim: float = 0.0, on: float = 1.0) -> np.ndarray:
        """The picture with all skin leaning by a slope of x along the layout to the right and y up it, and getting exp(dim) as much light; on: how much of the heights is worn."""
        self.page.evaluate(f"()=>{{const u=beside.stage.others.skin.uniforms;u.restTip.value.set({x},{y},{on},u.restTip.value.w);u.restDim.value={dim};beside.settle(.05)}}")
        return self.take()

    def wear(self, layer: np.ndarray) -> None:
        """layer: SIDE x SIDE x 4 bytes, from `layer`."""
        v = layer
        self.page.evaluate(
            """async(text)=>{const raw=Uint8Array.from(atob(text),c=>c.charCodeAt(0)),{T,stage}=beside,u=stage.others.skin.uniforms,n=Math.sqrt(raw.length/4),from=new T.DataTexture(raw,n,n);
            Object.assign(from,{flipY:false,colorSpace:T.NoColorSpace,generateMipmaps:false,minFilter:T.LinearFilter,needsUpdate:true});
            beside.renderer.copyTextureToTexture(from,u.skinPigment.value,new T.Box2(new T.Vector2(0,0),new T.Vector2(n,n)),new T.Vector3(0,0,u.restTip.value.w));from.dispose();beside.settle(.1)}""",
            base64.b64encode(v.tobytes()).decode(),
        )

    def values(self, expression: str) -> np.ndarray:
        """Values of the shader in place of the picture, 0 to 1 in each of three colours."""
        run = lambda text: self.page.evaluate(f"async()=>{{const p=await import('/lab/skin/probe.js');window.off?.();beside.stage.lens.on=false;window.off=p.show('{text}');beside.settle(.05)}}")
        light = lambda im: film.scene(film.linear(im)).astype(np.float32)
        if self.grey is None or self.grey[0] != self.shot:
            run("vec3(.2)")
            g = light(self.take())
            h, w = g.shape[:2]
            self.grey = self.shot, np.median(g[h // 2 - 20 : h // 2 + 20, w // 2 - 20 : w // 2 + 20].reshape(-1, 3), 0) / 0.2
        run(f"({expression})*.3+.05")
        v = (light(self.take()) / self.grey[1] - 0.05) / 0.3
        self.page.evaluate("()=>{window.off?.();window.off=null;beside.stage.lens.on=true;beside.settle(.05)}")
        return v

    def layout(self) -> np.ndarray:
        """Which place of the layout every pixel shows (left to right, top to bottom, 0 to 1), not a number where it shows no skin."""
        at, sure = None, None
        for k in (1, 16, 256):
            v = self.values(f"vec3(fract(vSkinUv*{k}.),.5)")
            ok = np.abs(v[..., 2] - 0.5) < 0.05
            f = v[..., :2]
            if at is None:
                at, sure = f.copy(), ok
            else:
                turn = np.rint(at * k - f)
                new = (turn + f) / k
                sure = sure & ok & (np.abs(new - at).max(2) * k < 0.4)
                at = new
        at[~sure] = np.nan
        return at.astype(np.float32)
