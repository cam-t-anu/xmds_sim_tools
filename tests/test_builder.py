"""The layout builder, on a temporary copy of the layouts (nothing real is ever saved)."""
import os
import glob

import pytest

from conftest import Page, copy_layouts

pytestmark = pytest.mark.browser

B = ".tab.builder:not([hidden])"


@pytest.fixture
def builder_server(start_server, layouts, tmp_path):
    lay = copy_layouts(layouts, str(tmp_path / "layouts"))
    return start_server(lay, "--layouts-dir", lay, "--browse-root", os.path.dirname(layouts)), lay


@pytest.fixture
def bpage(browser, builder_server):
    pg = Page(browser, builder_server[0].url + "/", width=1700, height=950)
    yield pg
    pg.close()


def section(p, title):
    return p.locator(f"{B} details.b-sec").filter(has=p.locator("summary", has_text=title)).first


def field(sec, label):
    return sec.locator("label.b-field").filter(has_text=label).first


def wait_preview(pg):
    return pg.wait_loaded(f"{B} .b-preview")


def data_folder(lay):
    """A folder of runs used by the layouts under test (from a fileset glob or member)."""
    from xmds_visualiser.layout import parse_layout
    from xmds_visualiser.layout import REGISTRY
    for f in sorted(glob.glob(os.path.join(lay, "*.xml"))):
        for src in parse_layout(f)["sources"].values():
            if src["kind"] == "set" and len(src["members"]) > 2:
                return os.path.dirname(REGISTRY[src["members"][0]["key"]])
    pytest.skip("no fileset with 3+ runs to build from")


def test_new_demo_from_a_folder(bpage, builder_server):
    server, lay = builder_server
    p = bpage.page
    n0 = bpage.tab_count()
    p.click("#new-btn")
    p.wait_for_selector(f"{B} .b-placeholder")
    field(section(p, "Demo"), "Title").locator("input").fill("Built by the tests")
    p.click(f"{B} >> text=Add files from a folder")
    p.fill(".b-modal .b-path", data_folder(lay))
    p.press(".b-modal .b-path", "Enter")
    p.wait_for_selector(".b-modal .b-files tbody tr")
    p.locator(".b-modal .b-files thead input[type=checkbox]").check()
    p.click(".b-modal button.primary")
    st = wait_preview(bpage)
    assert len(st) >= 4 and not [s for s in st if s["err"]], st
    # every panel type on one new panel, each must render or report cleanly
    p.locator(f"{B} .b-rowblock").first.locator("text=＋ panel").click()
    for t in ["xsec", "trace", "profile", "transverse", "sweep", "text", "zt"]:
        field(section(p, "Selected panel"), "Type").locator("select").select_option(t)
        p.wait_for_timeout(700)
        wait_preview(bpage)
    # duplicate, move to a new row, delete
    sec = section(p, "Selected panel")
    sec.locator("button", has_text="Duplicate").click()
    field(section(p, "Selected panel"), "Row").locator("select").select_option("new")
    p.wait_for_timeout(600)
    section(p, "Selected panel").locator("button", has_text="Delete").click()
    st = wait_preview(bpage)
    assert not [s for s in st if s["err"]], st
    p.locator(f"{B} .b-save button.primary").click()
    p.wait_for_function(f"() => /Saved/.test(document.querySelector('{B} .b-status').textContent)")
    assert os.path.isfile(os.path.join(lay, "built-by-the-tests.xml"))
    assert bpage.tab_count() == n0 + 2                       # the new demo, and the builder
    bpage.screenshot("builder_new_demo.png")
    bpage.assert_clean()


def test_edit_an_existing_demo(bpage, builder_server):
    server, lay = builder_server
    p = bpage.page
    first = sorted(f for f in os.listdir(lay) if f.endswith(".xml"))[0]
    before = open(os.path.join(lay, first), encoding="utf-8").read()
    bpage.open_tab(0)
    p.click("#tab-host > .tab:not([hidden]) .edit-btn")
    p.wait_for_selector(f"{B} .b-side")
    wait_preview(bpage)
    sec = section(p, "Demo")
    sec.locator("summary").click()
    sec.locator("textarea").fill("Edited by the tests: <b>bold</b>.")
    p.locator(f"{B} .b-chip-main").first.click()
    field(section(p, "Selected panel"), "Title").locator("input").fill("Edited title")
    p.wait_for_timeout(700)
    wait_preview(bpage)
    assert p.locator(f"{B} .b-preview .panel .title").first.inner_text() == "Edited title"
    # a broken XML edit is reported and nothing breaks
    xml = section(p, "XML")
    xml.locator("summary").click()
    p.wait_for_function(f"() => document.querySelector('{B} textarea.b-xml').value.includes('</demo>')")
    good = xml.locator("textarea").input_value()
    xml.locator("textarea").fill(good.replace("</demo>", ""))
    xml.locator("button", has_text="Apply XML").click()
    assert "XML error" in p.locator(f"{B} .b-status").inner_text()
    p.locator(f"{B} .b-save button.primary").click()
    p.wait_for_function(f"() => /Saved/.test(document.querySelector('{B} .b-status').textContent)")
    after = open(os.path.join(lay, first), encoding="utf-8").read()
    assert "Edited by the tests" in after and "Edited title" in after and after != before
    # the demo tab shows the edit
    st = bpage.open_tab(0)
    assert "Edited by the tests" in p.locator("#tab-host > .tab:not([hidden]) > .description").inner_text()
    assert st[0]["title"] == "Edited title"
    bpage.assert_clean()


def test_rename_remove_and_revert(bpage, builder_server):
    p = bpage.page
    bpage.open_tab(0)
    p.click("#tab-host > .tab:not([hidden]) .edit-btn")
    p.wait_for_selector(f"{B} .b-side")
    wait_preview(bpage)
    files = section(p, "Files")
    first_id = files.locator(".b-card .b-id").first
    old = first_id.input_value()
    first_id.fill("renamed_source")
    first_id.press("Enter")
    p.wait_for_timeout(700)
    st = wait_preview(bpage)
    assert not [s for s in st if s["err"]], st               # panels followed the rename
    xml = section(p, "XML")
    xml.locator("summary").click()
    p.wait_for_function(f"() => document.querySelector('{B} textarea.b-xml').value.includes('</demo>')")
    assert f'source="{old}"' not in xml.locator("textarea").input_value()
    # removing a source used by panels removes them too (after confirming)
    section(p, "Files").locator(".b-card .b-x").first.click()
    p.wait_for_timeout(700)
    # revert brings everything back
    p.locator(f"{B} .b-save button", has_text="Revert").click()
    p.wait_for_timeout(700)
    st = wait_preview(bpage)
    assert section(p, "Files").locator(".b-card .b-id").first.input_value() == old
    assert not [s for s in st if s["err"]]
    # closing an edited builder asks first (accepted by the test page)
    p.locator(f"{B} .b-save button", has_text="Revert").click()
    p.locator("#tabs button.active .close").click()
    p.wait_for_timeout(300)
    assert not p.locator(B).count()
    bpage.assert_clean()


def test_save_never_overwrites_another_file_silently(bpage, builder_server):
    server, lay = builder_server
    p = bpage.page
    bpage.dialog_action = "dismiss"
    p.click("#new-btn")
    p.click(f"{B} >> text=Add files from a folder")
    p.fill(".b-modal .b-path", data_folder(lay))
    p.press(".b-modal .b-path", "Enter")
    p.wait_for_selector(".b-modal .b-files tbody tr")
    p.locator(".b-modal .b-files tbody tr").first.click()
    p.locator(".b-modal button", has_text="separate").click()
    wait_preview(bpage)
    existing = sorted(f for f in os.listdir(lay) if f.endswith(".xml"))[0]
    before = open(os.path.join(lay, existing), encoding="utf-8").read()
    p.fill(f"{B} .b-save input", existing)
    p.locator(f"{B} .b-save button.primary").click()
    p.wait_for_timeout(1000)
    assert any("already exists" in m for m in bpage.dialogs), bpage.dialogs
    assert open(os.path.join(lay, existing), encoding="utf-8").read() == before
