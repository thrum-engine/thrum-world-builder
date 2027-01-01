"""Goes through /showcase.html as a visitor would: clicks every chapter and every choice, photographs each, and says what went wrong.

    unset THRUM_OFFLINE; export THRUM_POD=pod3
    python3 thrum_pipeline/sculpt/joint/away.py --page ciara-v8 --with tests/showcase_pictures.py --get <out> -- python tests/showcase_pictures.py <out> [what ...]

what: open (how it begins), wide (everything at 1440 x 900), phone (what a phone gets, and the main things of the live page at 390 x 844), tour, keys (everything without a mouse), playground (the studies' page still opens), or the ids of single
chapters (close photo feel voice move touch water wear light inside), with @phone behind them for the small screen. Nothing named: all of it.
Ends with 1 if a choice did not come on, a part broke, a picture has colours that nothing on her has, or the console said more than the one known 404.
"""
import io, signal, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1]); WHAT = sys.argv[2:] or ["open", "wide", "phone", "tour", "keys", "playground"]; OUT.mkdir(parents=True, exist_ok=True)
PAGE = "http://127.0.0.1:5173"
CHAPTERS = "close photo feel voice move touch water wear light inside".split()
# How long a choice needs before it shows what it does, in seconds. Anything else: 2.2.
SLOW = {"photo": 5, "wear": 6, "light": 3.5, "inside": 3, "voice": 2.6, "move": 3.2, "touch": 2.75, "water": 2.4, "feel": 1.9}
ON_PHONE = {"close": None, "photo": ["hair_front", "face"], "feel": ["Joy", "body Blushing"], "voice": ["back"], "move": ["Walk", "Sit"], "touch": ["cheek"], "water": ["pour"], "wear": ["dress"], "light": ["Evening", "Window"], "inside": ["clay", "guides"]}
faults, start = [], time.time()
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("too long")))


def say(*words):
    print(f"{time.time() - start:5.0f}s", *words, flush=True)


def visit(browser, phone=False, query="?seed=3"):
    c = browser.new_context(viewport={"width": 390, "height": 844} if phone else {"width": 1440, "height": 900}, device_scale_factor=2 if phone else 1, has_touch=bool(phone), is_mobile=bool(phone))
    page = c.new_page(); page.said = []
    page.on("console", lambda m: page.said.append(m.text[:400]) if m.type == "error" else None); page.on("pageerror", lambda e: page.said.append("thrown: " + str(e)[:400]))
    page.on("response", lambda r: page.said.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.goto(PAGE + "/showcase.html" + query + ("&tier=desk" if phone == "live" else ""), wait_until="commit", timeout=60_000)
    return page


def strange(picture):
    """How many points have a colour that neither skin, hair, cloth nor any of her places has. That is how broken numbers look. Of 384 pictures of 30 December it picked out 36, and all 36 were broken."""
    a = np.asarray(Image.open(io.BytesIO(picture)).convert("RGB")).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    magenta, cyan, green = (int(m.sum()) for m in ((r > 90) & (b > 70) & (g < np.minimum(r, b) * .35), (g > 120) & (b > 120) & (r < np.minimum(g, b) * .35), (g > 140) & (r < g * .45) & (b < g * .45)))
    return magenta * (magenta > 3) + cyan * (cyan > 30) + green * (green > 30)


ROLES = """async()=>{const p=showcase,s=p.stage,V=s.camera.position.clone().constructor,out={};p.page.shoot('whole',.01);await new Promise(r=>setTimeout(r,900))
  for(const n of ['Head','LeftForeArm','Spine1','Hips']){const b=s.bone(n),q=b.localToWorld((b.children.find(c=>c.isBone)??b).position.clone().multiplyScalar(.5)),[x,y]=p.play.rig.spot(q);out[n]=p.play.down({id:'test',x,y}).role;p.play.up('test')}return out}"""
HIGHEST = """async()=>{const y=()=>showcase.stage.bone('Hips').matrixWorld.elements[13],frame=()=>new Promise(requestAnimationFrame);let low=9,high=0,t=performance.now()
  while(performance.now()-t<1800){low=Math.min(low,y());high=Math.max(high,y());await frame()}t=performance.now();while(performance.now()-t<2500&&y()<low+.9*(high-low))await frame()}"""


def shot(page, name, facing=True):
    if facing:  # not in the middle of a blink, or while she looks elsewhere
        page.evaluate("window.showcase?.page?.facing(2.5)")
    n = strange(page.screenshot(path=str(OUT / f"{name}.jpg"), type="jpeg", quality=88))
    if n:
        faults.append(f"{name}.jpg: {n} points in magenta, cyan or bright green"); say("STRANGE COLOURS", name, n)


def awake(page, whole=True):
    page.wait_for_function("window.showcase", timeout=400_000)
    if whole:
        page.evaluate("showcase.ready"); page.wait_for_timeout(2500)
    bad = page.evaluate("[...showcase.features.list.values()].filter(f=>f.state!=='on').map(f=>f.topic+' '+f.state+' '+f.note)")
    if bad:
        faults.append(f"parts not on: {bad}"); say("NOT ON", bad)


def leave(page, name):
    known = [s for s in dict.fromkeys(page.said) if s not in ("Failed to load resource: the server responded with a status of 404 (Not Found)",)]
    for s in known:
        say("console:", s)
    lost = [s for s in known if not s.startswith("404")]
    if lost:
        faults.append(f"{name}: the console said {lost[:3]}")
    said = page.evaluate("window.showcase?showcase.errors:[]")
    if said:
        faults.append(f"{name}: shaders said {said[:3]}")
    page.context.close()


def go_through(page, only=None, mark=""):
    names = page.evaluate("showcase.list.map(c=>c.name)")
    for k, chapter in enumerate(CHAPTERS):
        if only is not None and chapter not in only:
            continue
        page.click(f"#chapters button:nth-child({k + 1})"); page.wait_for_timeout(300)
        if page.get_attribute(f"#chapters button:nth-child({k + 1})", "aria-current") != "true":
            faults.append(f"{names[k]} did not open")
        page.wait_for_timeout(int(1000 * SLOW.get(chapter, 2.2)))
        ids = page.evaluate("[...document.querySelectorAll('#options button')].map(b=>b.option.id)")
        want = ids if not mark or not only or only.get(chapter) is None else only[chapter]
        shot(page, f"{mark}{chapter}")
        for i, o in enumerate(ids):
            if o not in want:
                continue
            b = page.locator("#options button").nth(i); b.scroll_into_view_if_needed(); b.click(); page.wait_for_timeout(250)
            page.wait_for_timeout(int(1000 * SLOW.get(chapter, 2.2)))
            if o.startswith("body ") or o == "blood":  # blood takes its time
                page.wait_for_timeout(5000)
            if o == "Sit":  # she walks up to the stool first
                page.wait_for_timeout(3000)
            if o in ("Jump", "Jacks", "Hops"):  # in the air, not on the ground between two
                page.evaluate(HIGHEST)
            shot(page, f"{mark}{chapter}_{o.replace('body ', '').replace(' ', '_')}", chapter not in ("feel", "voice", "move", "touch", "water"))
            on = page.evaluate("i=>{const b=document.querySelectorAll('#options button')[i];return b.option.on?.(showcase.page)??b.getAttribute('aria-pressed')==='true'}", i)
            if not on and o not in ("dry", "turn", "body Calm", "Jump", "help"):
                faults.append(f"{names[k]}, {o}: it is not on")
        if chapter == "touch":  # only face, forearms and hands answer to a finger; anywhere else it turns the view
            roles = page.evaluate(ROLES)
            if roles != {"Head": "touch", "LeftForeArm": "touch", "Spine1": "camera", "Hips": "camera"}:
                faults.append(f"a finger does {roles}")
        s = page.evaluate("({scale:showcase.cost.scale,gap:+showcase.cost.gap.toFixed(1),gpu:+(showcase.cost.gpu??0).toFixed(1),script:+showcase.cost.script.toFixed(1),ink:document.body.dataset.ink})")
        say(mark + chapter, s)


with sync_playwright() as pw:
    exe = next(iter(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*")), None)
    b = pw.chromium.launch(headless=True, **({"executable_path": str(exe)} if exe else {}), args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling", "--disable-partial-raster", "--disable-gpu-rasterization", "--autoplay-policy=no-user-gesture-required"])
    try:
        for what in WHAT:
            signal.alarm(900)
            try:
                if what == "open":
                    for phone in (False, "live"):
                        mark, page = "phone_" if phone else "", visit(b, phone)
                        page.wait_for_selector("#photo.here", timeout=60_000); page.wait_for_timeout(700); shot(page, mark + "opening_1_photograph")
                        page.wait_for_function("window.showcase", timeout=400_000); page.wait_for_timeout(1900); shot(page, mark + "opening_2_line")
                        awake(page); shot(page, mark + "opening_3_alive"); say("opened", mark); leave(page, "opening")
                elif what == "wide":
                    page = visit(b); awake(page); go_through(page); leave(page, "wide")
                elif what == "phone":
                    page = visit(b, True); page.wait_for_function("window.showcase&&showcase.still", timeout=60_000); page.wait_for_timeout(900); shot(page, "phone_notice")
                    page.tap("#options .pictures button:nth-child(2)"); page.wait_for_timeout(900); shot(page, "phone_notice_close"); leave(page, "phone notice")
                    page = visit(b, "live"); awake(page); go_through(page, ON_PHONE, "phone_"); leave(page, "phone")
                elif what == "tour":
                    page = visit(b); awake(page); page.click("#tour"); steps = page.evaluate("showcase.tour.seconds")
                    for i in range(14):
                        page.wait_for_timeout(int(1000 * steps / 14) - 250); shot(page, f"tour_{i + 1:02d}", False); say("tour", i + 1, page.evaluate("[showcase.tour.on,showcase.tour.step]"))
                    page.wait_for_function("!showcase.tour.on", timeout=30_000)
                    page.click("#tour"); page.wait_for_timeout(2500); page.mouse.move(700, 300); page.mouse.down(); page.mouse.up()
                    if page.evaluate("showcase.tour.on"):
                        faults.append("the tour goes on after a touch")
                    leave(page, "tour")
                elif what == "keys":
                    page = visit(b); awake(page); press = page.keyboard.press; focus = lambda: page.evaluate("document.activeElement.textContent||document.activeElement.tagName")
                    page.evaluate("document.activeElement.blur()"); press("Tab")
                    if focus() != "CANVAS":
                        faults.append(f"the first thing the keys reach is {focus()}")
                    a = page.evaluate("[showcase.view.goal.yaw,showcase.view.goal.high]"); page.keyboard.down("ArrowLeft"); page.wait_for_timeout(500); page.keyboard.up("ArrowLeft"); press("+"); page.wait_for_timeout(300)
                    n = page.evaluate("[showcase.view.goal.yaw,showcase.view.goal.high]")
                    if abs(n[0] - a[0]) < .1 or n[1] >= a[1]:
                        faults.append(f"keys do not move the camera: {a} {n}")
                    shot(page, "keys_turned"); seen = []
                    for _ in range(40):
                        press("Tab"); seen.append(focus())
                        if seen[-1] == "What she is made of":
                            press("Enter"); page.wait_for_timeout(1800); shot(page, "keys_chapter"); break
                    names = page.evaluate("showcase.list.map(c=>c.name)")
                    if [x for x in names if x not in seen]:
                        faults.append(f"keys do not reach {[x for x in names if x not in seen]}")
                    page.evaluate("document.activeElement.blur()"); reached = []
                    for _ in range(40):
                        press("Tab"); reached.append(page.evaluate("document.activeElement.id||document.activeElement.textContent"))
                        if reached[-1] == "cut":
                            a = page.evaluate("showcase.layers.split"); [press("ArrowRight") for _ in range(5)]; page.wait_for_timeout(300); shot(page, "keys_line")
                            if page.evaluate("showcase.layers.split") <= a:
                                faults.append("keys do not move the line")
                            break
                    else:
                        faults.append(f"keys do not reach the line, only {reached}")
                    say("keys", seen[:14], reached[-1]); leave(page, "keys")
                elif what == "playground":
                    page = visit(b, query="?none"); page.goto(PAGE + "/lab/playground.html?c=ciara-v8", wait_until="commit")
                    page.wait_for_function("window.play&&document.querySelector('canvas').classList.contains('here')", timeout=300_000)
                    page.wait_for_function("[...play.features.list.values()].every(f=>['on','off','broken','missing'].includes(f.state))", timeout=300_000); page.wait_for_timeout(3000)
                    shot(page, "playground"); say("playground", page.evaluate("[...play.features.list.values()].map(f=>f.topic+' '+f.state).join(', ')"))
                    # a finger on her, a turn beside her, the clock by hand
                    a = page.evaluate("play.rig.goal.yaw"); page.mouse.move(120, 400); page.mouse.down(); page.mouse.move(260, 400, steps=6); page.mouse.up(); turned = page.evaluate("play.rig.goal.yaw") - a
                    page.evaluate("play.rig.still();play.shoot('Face')"); page.wait_for_timeout(1500); w = page.evaluate("innerWidth-304"); page.mouse.move(w / 2, 470); page.mouse.down(); page.wait_for_timeout(500); held = page.evaluate("play.stage.hands[0].on"); page.mouse.up()
                    t = page.evaluate("(()=>{play.hold(true);const a=play.advance(.5),b=play.advance(.5);play.hold(false);return b-a})()"); bench = page.evaluate("play.bench(30)")
                    say("playground: turned", round(turned, 2), "held", held, "clock", round(t, 3), bench)
                    if abs(turned) < .1 or not held or abs(t - .5) > .01 or page.evaluate("play.features.said.length"):
                        faults.append("the studies' page does not work as before")
                    leave(page, "playground")
                else:
                    ids = what.split("@")[0].split("+"); phone = "@phone" in what and "live"
                    page = visit(b, phone); awake(page); go_through(page, {i: None for i in ids}, "phone_" if phone else ""); leave(page, what)
            except Exception as e:
                faults.append(f"{what}: {str(e)[:500]}"); say("FAILED", what, str(e)[:900])
                try:
                    shot(page, f"failed_{what}"); leave(page, what)
                except Exception:
                    pass
    finally:
        signal.alarm(20)
        b.close()
        signal.alarm(0)
print("\n".join(["", "FAULTS", *faults]) if faults else "\nall well", flush=True)
sys.exit(1 if faults else 0)
