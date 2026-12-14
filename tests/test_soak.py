"""A long presenter-style session with random actions, watching for errors and memory growth.

    python -m pytest -m soak --soak-minutes 20 --layouts ~/Thesis/demos/layouts

Writes tests/artifacts/soak_<time>.csv (server memory, its cache, the page's JS heap, the
number of page elements, every 20 s) so a slow leak can be seen even when the test passes.
"""
import os
import csv
import time
import random

import pytest

from conftest import ARTIFACTS, Page

pytestmark = [pytest.mark.soak, pytest.mark.browser]

KEYS = ["ArrowRight", "ArrowLeft", "Shift+ArrowRight", "Shift+ArrowLeft", "ArrowUp", "ArrowDown",
        "Shift+ArrowUp", "Home", "End", "l", "m", "]", "[", "+", "-"]


def metrics(pg, server):
    js = pg.page.evaluate("""() => ({heap: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : -1,
                                     nodes: document.getElementsByTagName('*').length})""")
    h = server.json("/api/health")
    return dict(server_rss_mb=round(server.rss_mb(), 1), cached_mb=h["cached_mb"], open_files=h["open_files"],
                js_heap_mb=round(js["heap"], 1), dom_nodes=js["nodes"])


def full_lap(pg):
    """Every tab, every selector position: after this everything has been loaded once."""
    p = pg.page
    for i in range(pg.tab_count()):
        pg.open_tab(i)
        nxt = p.locator("#tab-host > .tab:not([hidden]) .toolbar button[title^='next']")
        sl = p.locator("#tab-host > .tab:not([hidden]) .toolbar input[type=range]:not(.tslider):not(.zslider)")
        for k in range(sl.count()):
            for _ in range(int(sl.nth(k).get_attribute("max"))):
                nxt.nth(k).click()
                pg.wait_loaded()
        btns = p.locator("#tab-host > .tab:not([hidden]) .toolbar .seg button[title]")
        for k in range(btns.count()):
            btns.nth(k).click()
            pg.wait_loaded()


def random_action(pg, rng):
    p = pg.page
    vis = "#tab-host > .tab:not([hidden])"
    r = rng.random()
    if r < 0.15:
        p.locator("#tabs button").nth(rng.randrange(pg.tab_count())).click()
    elif r < 0.40:
        cv = p.locator(f"{vis} .panel canvas:not(.overlay)")
        if cv.count():
            box = cv.nth(rng.randrange(cv.count())).bounding_box()
            if box:
                x, y = box["x"] + box["width"] * rng.uniform(0.15, 0.9), box["y"] + box["height"] * rng.uniform(0.1, 0.85)
                p.mouse.move(x, y)
                p.mouse.click(x, y)
    elif r < 0.65:
        p.locator("body").click(position={"x": 3, "y": 3})
        for _ in range(rng.randrange(1, 12)):
            p.keyboard.press(rng.choice(KEYS))
    elif r < 0.80:
        b = p.locator(f"{vis} .toolbar button[title^='next'], {vis} .toolbar button[title^='previous'], {vis} .toolbar .seg button[title]")
        if b.count():
            b.nth(rng.randrange(b.count())).click()
    elif r < 0.90:
        p.locator("body").click(position={"x": 3, "y": 3})
        p.keyboard.press(" ")
        p.wait_for_timeout(rng.randrange(500, 3000))
        p.keyboard.press(" ")
    elif r < 0.95:
        p.set_viewport_size({"width": rng.choice([1024, 1280, 1600, 1920]), "height": rng.choice([700, 800, 900, 1080])})
    elif r < 0.98:
        p.click("#theme-btn")
    else:
        p.reload()
        p.wait_for_selector("#tabs button")
    pg.wait_loaded(timeout=600)


def test_presenter_session(browser, server, request):
    minutes = request.config.getoption("--soak-minutes")
    rng = random.Random(12345)
    pg = Page(browser, server.url + "/")
    out = os.path.join(ARTIFACTS, time.strftime("soak_%Y%m%d_%H%M%S.csv"))
    rows = []
    t0 = time.monotonic()
    full_lap(pg)                                              # warm everything up once
    base = metrics(pg, server)
    rows.append(dict(t_s=round(time.monotonic() - t0), actions=0, **base))
    actions, last = 0, time.monotonic()
    while time.monotonic() - t0 < minutes * 60:
        random_action(pg, rng)
        actions += 1
        assert server.alive(), "the server died"
        assert not pg.errors, pg.errors
        if time.monotonic() - last > 20:
            last = time.monotonic()
            rows.append(dict(t_s=round(last - t0), actions=actions, **metrics(pg, server)))
    rows.append(dict(t_s=round(time.monotonic() - t0), actions=actions, **metrics(pg, server)))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    end = rows[-1]
    print(f"\n{actions} actions in {minutes} min; metrics in {out}")
    print(f"start {base}\nend   {end}")
    pg.assert_clean()
    server.check_healthy()
    limit = server.json("/api/health")["limit_mb"]
    assert end["cached_mb"] <= limit * 1.05, end
    assert end["server_rss_mb"] <= base["server_rss_mb"] + 0.5 * limit + 200, \
        f"server memory grew from {base['server_rss_mb']} to {end['server_rss_mb']} MB"
    if base["js_heap_mb"] > 0:
        assert end["js_heap_mb"] <= max(2.5 * base["js_heap_mb"], base["js_heap_mb"] + 300), \
            f"page memory grew from {base['js_heap_mb']} to {end['js_heap_mb']} MB"
    assert end["dom_nodes"] <= 3 * base["dom_nodes"] + 500, "page elements keep accumulating"
    pg.close()
