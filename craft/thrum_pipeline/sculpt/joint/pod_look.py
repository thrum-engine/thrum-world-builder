"""The end of `pod.py page`: one picture of the page by the rented machine's own card, so that a machine that cannot draw says so at once.

    bash pod_draw.sh python pod_look.py <id> <picture.jpg>

It also has the card's driver build the page's shaders, which takes a minute or more the first time.
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

who, out = sys.argv[1], Path(sys.argv[2])
exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"))
STATE = "Object.fromEntries([...play.features.list.values()].map(f=>[f.topic,f.state]))"
CARD = "(g=>g&&g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL))(document.createElement('canvas').getContext('webgl2'))"
t = time.time()
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=str(exe), args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
    page = browser.new_page(viewport={"width": 900, "height": 1000})
    page.add_init_script("addEventListener('webglcontextlost',()=>{window.dropped=true},true)")
    page.goto(f"http://127.0.0.1:5173/lab/playground.html?c={who}&keep=1&bare=1&tier=desk", wait_until="domcontentloaded")
    card = page.evaluate(CARD) or "no WebGL 2"
    if "NVIDIA" not in card or "SwiftShader" in card:
        raise SystemExit(f"This machine does not draw with its card but with: {card}. Its container has no graphics driver (NVIDIA_DRIVER_CAPABILITIES): rent another.")
    page.wait_for_function(f"window.play?.stage&&play.features.list.size&&!Object.values({STATE}).includes('loading')", timeout=600_000)
    time.sleep(3)
    parts, dropped = page.evaluate(STATE), page.evaluate("window.dropped===true")
    out.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out), type="jpeg", quality=90)
    browser.close()
broken = [k for k, v in parts.items() if v != "on"]
print(f"{card}\n{len(parts) - len(broken)} of {len(parts)} parts on{', not: ' + ', '.join(broken) if broken else ''}; picture after {time.time() - t:.0f} s")
if broken or dropped:
    raise SystemExit("The page lost the card while it was drawn." if dropped else "Not every part of the page works there.")
