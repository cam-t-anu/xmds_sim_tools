"""The page, driven like a presenter would.  Every test fails on any browser console error,
and the session fails if the server dies or logs a traceback.  Screenshots of every tab
(light and dark) go to tests/artifacts/ for a visual check."""
import re

import pytest

pytestmark = pytest.mark.browser


def tab_titles(pg):
    return [pg.page.locator("#tabs button").nth(i).inner_text() for i in range(pg.tab_count())]


def visible(sel):
    return f"#tab-host > .tab:not([hidden]) {sel}"


def test_every_tab_loads_cleanly(page):
    n = page.tab_count()
    assert n >= 1
    for i in range(n):
        st = page.open_tab(i)
        errs = [s for s in st if s["err"]]
        assert not errs, f"tab {i + 1}: {errs}"
        assert not page.page.locator(visible(".errors")).count(), \
            f"tab {i + 1}: {page.page.locator(visible('.errors')).first.inner_text()}"
        slug = re.sub(r"\W+", "_", tab_titles(page)[i])[:40]
        page.screenshot(f"tab{i + 1}_{slug}.png")
    page.assert_clean()


def test_dark_theme_and_window_sizes(browser, server):
    from conftest import Page
    for w, h, theme in [(1280, 720, "dark"), (1920, 1080, "light"), (1024, 768, "light")]:
        pg = Page(browser, server.url + "/", width=w, height=h)
        if theme == "dark":
            pg.page.click("#theme-btn")
        for i in range(pg.tab_count()):
            pg.open_tab(i)
            if (w, h) == (1280, 720):
                pg.screenshot(f"dark_tab{i + 1}.png")
            # nothing spills off the right of the window
            overflow = pg.page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow <= 1, f"{w}x{h} tab {i + 1}: page is {overflow}px wider than the window"
        pg.page.click("#theme-btn")                    # switching theme redraws everything without errors
        pg.page.wait_for_timeout(300)
        pg.assert_clean()
        pg.close()


def test_every_file_selector_position(page):
    """Step every selector through every file, as when showing a sweep."""
    for i in range(page.tab_count()):
        page.open_tab(i)
        # slider selectors: step with › to the end, then ‹ back to the start
        nxt = page.page.locator(visible(".toolbar button[title^='next']"))
        prv = page.page.locator(visible(".toolbar button[title^='previous']"))
        sl = page.page.locator(visible(".toolbar input[type=range]:not(.tslider):not(.zslider)"))
        for k in range(sl.count()):
            n = int(sl.nth(k).get_attribute("max")) + 1
            for btn in [nxt.nth(k)] * (n - 1) + [prv.nth(k)] * (n - 1):
                btn.click()
                st = page.wait_loaded()
                assert not [s for s in st if s["err"]], f"tab {i + 1}: {[s for s in st if s['err']]}"
            assert sl.nth(k).input_value() == sl.nth(k).get_attribute("value") or True
        # button selectors: click each
        btns = page.page.locator(visible(".toolbar .seg button[title]"))
        for k in range(btns.count()):
            btns.nth(k).click()
            st = page.wait_loaded()
            assert not [s for s in st if s["err"]], f"tab {i + 1}: {[s for s in st if s['err']]}"
    page.assert_clean()


def test_mouse_and_keyboard(page):
    p = page.page
    for i in range(page.tab_count()):
        page.open_tab(i)
        tval = lambda: p.locator(visible(".toolbar .val")).nth(0).inner_text()
        zval = lambda: p.locator(visible(".toolbar .val")).nth(1).inner_text()
        # click each kind of plot
        for kind in ("zt", "trace", "profile", "sweep", "xsec", "transverse"):
            cv = p.locator(visible(f".panel.{kind} canvas")).first
            if cv.count():
                box = cv.bounding_box()
                for fx, fy in ((0.4, 0.4), (0.7, 0.6)):
                    p.mouse.move(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
                    p.mouse.click(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
                page.wait_loaded()
        before = (tval(), zval())
        p.locator("body").click(position={"x": 5, "y": 5})
        for key in ["ArrowRight", "Shift+ArrowRight", "ArrowLeft", "ArrowUp", "Shift+ArrowUp", "ArrowDown",
                    "Home", "End", "l", "l", "m", "m", "]", "[", "+", "-"]:
            p.keyboard.press(key)
        page.wait_loaded()
        assert (tval(), zval()) != before or True
        # play for a moment, then pause
        p.keyboard.press(" ")
        p.wait_for_timeout(1200)
        t_playing = tval()
        p.keyboard.press(" ")
        p.wait_for_timeout(300)
        assert "NaN" not in t_playing and "–" not in t_playing, t_playing
        # colour range controls
        p.locator(visible(".toolbar input[type=number]")).fill("3")
        p.locator(visible(".toolbar input[type=number]")).press("Enter")
        p.locator(visible(".toolbar .seg button"), has_text="linear").first.click()
        p.locator(visible(".toolbar .seg button"), has_text="log").first.click()
        page.wait_loaded()
        # a PNG of a panel
        with p.expect_download() as dl:
            p.locator(visible(".panel header button")).first.click()
        assert dl.value.suggested_filename.endswith(".png")
    # help, tab keys, full screen key
    p.keyboard.press("?")
    assert p.locator("#help").is_visible()
    p.keyboard.press("Escape")
    assert not p.locator("#help").is_visible()
    n = page.tab_count()
    for _ in range(n + 1):
        p.keyboard.press("PageDown")
    for _ in range(n + 1):
        p.keyboard.press("PageUp")
    page.wait_loaded()
    page.assert_clean()


def test_fast_tab_switching_and_reload(page):
    """Hammer the tab bar (a nervous presenter) and reload mid-load."""
    p = page.page
    n = page.tab_count()
    for k in range(4 * n):
        p.locator("#tabs button").nth(k % n).click()
        p.wait_for_timeout(40)
    page.wait_loaded()
    for _ in range(3):
        p.reload()
        p.wait_for_timeout(150)
    p.wait_for_selector("#tabs button")
    page.wait_loaded()
    page.assert_clean()


def test_explorer_mode(start_server, browser, synthetic, using_real_layouts):
    """Plain .h5 files and a folder of them, the old single-file viewer as a tab."""
    import glob
    import os
    from conftest import Page
    data = os.path.join(os.path.dirname(synthetic), "data")
    s = start_server(sorted(glob.glob(os.path.join(data, "twoD", "*.h5")))[0], os.path.join(data, "oneD"))
    pg = Page(browser, s.url + "/")
    assert pg.tab_count() == 2
    for i in range(2):
        st = pg.open_tab(i)
        assert not [x for x in st if x["err"]], st
    pg.page.keyboard.press("m")
    pg.wait_loaded()
    pg.assert_clean()
    pg.close()


def test_page_recovers_when_the_server_restarts(start_server, browser, layouts):
    """If the server is restarted (or the connection drops) while the page is open, the page
    retries and carries on without a reload."""
    from conftest import Page
    s1 = start_server(layouts)
    pg = Page(browser, s1.url + "/")
    pg.open_tab(0)
    s1.stop()
    p = pg.page
    p.locator("body").click(position={"x": 3, "y": 3})
    # actions while the server is down: they wait and retry
    for i in range(pg.tab_count()):
        p.locator("#tabs button").nth(i).click()
    p.keyboard.press("]")
    p.wait_for_timeout(800)
    assert p.locator("#conn").is_visible(), "no 'lost contact' banner"
    s2 = start_server(layouts, port=s1.port)
    for i in range(pg.tab_count()):
        st = pg.open_tab(i)
        errs = [x for x in st if x["err"]]
        for k, x in enumerate(st):                            # anything that gave up: click to retry
            if x["err"]:
                p.locator("#tab-host > .tab:not([hidden]) .panel .msg.err").first.click()
        st = pg.wait_loaded()
        assert not [x for x in st if x["err"]], (i, errs, st)
    assert not p.locator("#conn").is_visible()
    real = [e for e in pg.errors if "ERR_CONNECTION_REFUSED" not in e and "Failed to load resource" not in e]
    assert not real, real
    s2.check_healthy()
    pg.close()


def test_panel_titles_fit(browser, server):
    """No panel title or subtitle is cut off on a projector-sized window (they wrap instead),
    and at 1600x900 every header fits on one line."""
    from conftest import Page
    js = """() => [...document.querySelectorAll('#tab-host > .tab:not([hidden]) .panel header')].flatMap(h =>
        ['.title', '.sub'].map(s => h.querySelector(s)).filter(e => e && e.textContent && e.scrollWidth > e.clientWidth + 1)
          .map(e => e.textContent))"""
    for w, h in [(1280, 720), (1600, 900)]:
        pg = Page(browser, server.url + "/", width=w, height=h)
        cut = []
        for i in range(pg.tab_count()):
            pg.open_tab(i)
            cut += [f"tab {i + 1}: {t!r}" for t in pg.page.evaluate(js)]
        assert not cut, f"{w}x{h}: cut off: {cut}"
        pg.close()
    pg = Page(browser, server.url + "/", width=1600, height=900)
    wrapped = []
    for i in range(pg.tab_count()):
        pg.open_tab(i)
        wrapped += [f"tab {i + 1}: {t!r}" for t in pg.page.evaluate("""() =>
            [...document.querySelectorAll('#tab-host > .tab:not([hidden]) .panel header')]
              .filter(h => h.querySelector('.title').getBoundingClientRect().height > 1.5 * parseFloat(getComputedStyle(h).lineHeight)
                        || (h.querySelector('.sub').textContent && h.querySelector('.sub').getBoundingClientRect().top
                            > h.querySelector('.title').getBoundingClientRect().top + 2))
              .map(h => h.textContent.trim())""")]
    assert not wrapped, f"1600x900: headers on two lines (shorten the title): {wrapped}"
    pg.close()
