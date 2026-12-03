"""Record the README GIFs from the running app (python -m dka.server).

Drives Microsoft Edge (or Chromium) with Playwright, takes a screenshot
every few hundred milliseconds while a scenario plays, and writes an
optimised GIF per feature into assets/.

    python scripts/record_gifs.py [discover qa compare manager predict]
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parents[1] / "assets"
W, H, SCALE = 1280, 860, 0.75


class Recorder:
    def __init__(self, page):
        self.page, self.frames = page, []

    def snap(self, ms: int = 120):
        png = self.page.screenshot(type="png")
        img = Image.open(io.BytesIO(png)).convert("RGB")
        img = img.resize((int(W * SCALE), int(H * SCALE)), Image.LANCZOS)
        self.frames.append((img, ms))

    def hold(self, seconds: float, step: float = 0.5):
        for _ in range(max(1, int(seconds / step))):
            self.snap(int(step * 1000))

    def type(self, selector: str, text: str, every: int = 3):
        self.page.click(selector)
        for i, ch in enumerate(text):
            self.page.keyboard.type(ch)
            if i % every == 0:
                self.snap(70)
        self.snap(400)

    def wait_for(self, selector: str, timeout: float = 120, step: float = 0.6, keep: int = 4):
        """Wait for a result; keep only a few spinner frames so the GIF stays short."""
        start, waited = time.time(), 0
        while time.time() - start < timeout:
            if self.page.query_selector(selector):
                break
            if waited < keep:
                self.snap(int(step * 1000))
                waited += 1
            time.sleep(step)
        time.sleep(0.6)
        self.snap(300)

    def scroll(self, pixels: int, steps: int = 10):
        for _ in range(steps):
            self.page.mouse.wheel(0, pixels / steps)
            time.sleep(0.05)
            self.snap(90)

    def save(self, name: str):
        OUT.mkdir(exist_ok=True)
        palette = self.frames[-1][0].quantize(colors=200, method=Image.Quantize.MEDIANCUT)
        imgs = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f, _ in self.frames]
        imgs[0].save(OUT / f"{name}.gif", save_all=True, append_images=imgs[1:],
                     duration=[ms for _, ms in self.frames], loop=0, optimize=True, disposal=1)
        size = (OUT / f"{name}.gif").stat().st_size / 1e6
        print(f"{name}.gif  {len(imgs)} frames  {size:.1f} MB")


def tab(page, name):
    page.click(f"#tabs button[data-p={name}]")
    time.sleep(0.3)


def pick(rec, input_sel, text, nth=0):
    rec.type(input_sel, text)
    rec.page.wait_for_selector(f"{input_sel} + .drop [data-id]", timeout=20000)
    time.sleep(0.4)
    rec.snap(500)
    rec.page.locator(f"{input_sel} + .drop [data-id]").nth(nth).click()
    rec.snap(400)


def discover(rec):
    tab(rec.page, "discover"); rec.hold(0.8)
    rec.type("#dq", "یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن")
    rec.page.click("#dgo")
    rec.wait_for("#dout .prod")
    rec.hold(2.5)
    rec.scroll(420)
    rec.hold(2.5)


def qa(rec):
    tab(rec.page, "qa"); rec.hold(0.6)
    pick(rec, "#qp", "ضد آفتاب سینره")
    rec.page.click("#p-qa .chips .chip:nth-child(2)")
    rec.snap(600)
    rec.page.click("#qgo")
    rec.wait_for("#qout .points li")
    rec.hold(2.5)
    cid = rec.page.query_selector("#qout .points .cid")
    if cid:
        cid.click()
        time.sleep(0.4)
        rec.hold(2.0, 0.25)
    rec.scroll(380)
    rec.hold(2.0)


def compare(rec):
    tab(rec.page, "compare"); rec.hold(0.6)
    pick(rec, "#cp", "ضد آفتاب سینره", 0)
    pick(rec, "#cp", "ضد آفتاب سینره", 3)
    rec.page.click("#p-compare .chips .chip:nth-child(2)")
    rec.snap(600)
    rec.page.click("#cgo")
    rec.wait_for("#cout .md")
    rec.hold(2.5)
    rec.scroll(500, 14)
    rec.hold(2.0)
    rec.scroll(500, 14)
    rec.hold(2.5)


def manager(rec):
    tab(rec.page, "manager"); rec.hold(0.6)
    rec.type("#mq", "بازخورد کاربران درباره‌ی برندهای اصلی عطر و ادکلن مردانه چه تفاوتی دارد؟")
    rec.page.click("#mgo")
    rec.wait_for("#mout .bars")
    rec.hold(3.0)
    rec.scroll(400)
    rec.hold(2.5)


def predict(rec):
    tab(rec.page, "predict"); rec.hold(0.6)
    for text in ["جنسش خیلی بی کیفیت بود و بعد از یک هفته پاره شد، پولتون رو دور نریزید",
                 "هنوز استفاده نکردم، بسته بندی سالم رسید"]:
        rec.page.fill("#pq", "")
        rec.type("#pq", text, every=4)
        rec.page.click("#pgo")
        rec.wait_for("#pout .label")
        rec.hold(2.2)
        rec.page.evaluate("document.querySelector('#pout').innerHTML=''")


def api(rec):
    """Plug in another OpenAI-compatible API (here a local Ollama model) and call a tool."""
    tab(rec.page, "api"); rec.hold(0.8)
    rec.page.select_option("#apreset", index=3)
    rec.snap(500)
    rec.page.click("#atest")
    rec.wait_for("#amsg .ok-msg:not(:empty)", keep=3)
    rec.page.wait_for_function("document.querySelector('#amsg').textContent.includes('برقرار')", timeout=60000)
    rec.hold(1.5)
    rec.page.click("#asave")
    rec.hold(1.0)
    rec.page.select_option("#cend", index=1)
    rec.snap(600)
    rec.page.click("#csend")
    rec.page.wait_for_function("document.querySelector('#cstat').textContent.includes('ثانیه')", timeout=180000)
    time.sleep(0.5)
    rec.hold(2.0)
    rec.page.evaluate("document.querySelector('#cout').scrollTop=400")
    rec.hold(2.0)


SCENARIOS = {"discover": discover, "qa": qa, "compare": compare, "manager": manager, "predict": predict,
             "api": api}


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        for name in names:
            page = browser.new_page(viewport={"width": W, "height": H}, color_scheme="light",
                                    device_scale_factor=1)
            page.goto(URL)
            page.wait_for_function("document.querySelector('#st').textContent.includes('آماده')", timeout=180000)
            rec = Recorder(page)
            SCENARIOS[name](rec)
            rec.save(name)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
