"""Layout files: the ones under test parse cleanly and find their data; mistakes give clear
errors; saving round-trips."""
import os
import glob

import pytest

from xmds_visualiser.layout import (parse_layout, parse_layout_string, layout_for_saving, explorer_spec,
                                    LayoutError)


def layout_files(layouts):
    files = sorted(glob.glob(os.path.join(layouts, "*.xml")))
    assert files, f"no .xml layouts in {layouts}"
    return files


def test_layouts_parse_and_find_their_data(layouts):
    """Every layout parses, and every file and glob it names exists (a renamed or moved
    data file is caught here, before a talk)."""
    for f in layout_files(layouts):
        spec = parse_layout(f)
        assert not spec["errors"], f"{os.path.basename(f)}: {spec['errors']}"
        for sid, src in spec["sources"].items():
            assert src["members"], f"{os.path.basename(f)}: source '{sid}' has no files"
        assert sum(len(r["panels"]) for r in spec["rows"]) > 0


def test_layout_ids_are_unique(layouts):
    ids = [parse_layout(f)["id"] for f in layout_files(layouts)]
    assert len(ids) == len(set(ids)), f"duplicate demo ids: {ids} (the server renames them, but links break)"


def test_saving_round_trips(layouts, tmp_path):
    """Saving through the builder keeps the layout's meaning and its comments."""
    for f in layout_files(layouts):
        text = open(f, encoding="utf-8").read()
        out = tmp_path / os.path.basename(f)
        saved = layout_for_saving(text, str(out), base_dir=os.path.dirname(f))
        out.write_text(saved, encoding="utf-8")
        a, b = parse_layout(f), parse_layout(str(out))
        strip = lambda s: {k: v for k, v in s.items() if k not in ("xml", "path")}
        assert strip(a) == strip(b), os.path.basename(f)
        assert saved.count("<!--") == text.count("<!--"), f"{os.path.basename(f)}: comments lost"
        # saving twice changes nothing
        assert layout_for_saving(saved, str(out)) == saved


BAD = [
    ("<demo><row>", "XML syntax error"),
    ("<notademo/>", "root element must be <demo>"),
    ('<demo><file id="a" path="x.h5"/><panel type="zz" source="a"/></demo>', "type='zz'"),
    ('<demo><file id="a" path="x.h5"/><panel type="zt" source="b"/></demo>', "source 'b'"),
    ('<demo><file id="a" path="x.h5"/><panel type="zt" source="a" quantity="foo"/></demo>', "unknown quantity"),
    ('<demo><file id="a" path="x.h5"/><panel type="zt" source="a" level="7"/></demo>', "level='7'"),
    ('<demo><file id="a" path="x.h5"/><panel type="trace" source="a" z="middle"/></demo>', "z='middle'"),
    ('<demo><fileset id="s" glob="*.h5"/><panel type="sweep"><series source="s"/></panel></demo>', "needs x="),
    ('<demo><file id="a" path="x.h5"/><panel type="sweep" x="De"><series source="a"/></panel></demo>', "needs a <fileset>"),
    ('<demo><file id="a" path="x.h5"/><file id="a" path="y.h5"/><panel type="zt" source="a"/></demo>', "duplicate id"),
    ('<demo><file id="a" path="x.h5"/></demo>', "no <row> or <panel>"),
    ('<demo><file id="a" path="x.h5"/><bogus/><panel type="zt" source="a"/></demo>', "unknown element"),
    ('<demo><settings decades="many"/><file id="a" path="x.h5"/><panel type="zt" source="a"/></demo>', "not a number"),
]


@pytest.mark.parametrize("xml,expect", BAD)
def test_mistakes_are_reported_clearly(xml, expect, tmp_path):
    with pytest.raises(LayoutError, match=None) as exc:
        parse_layout_string(xml, str(tmp_path), name="bad.xml")
    assert expect in str(exc.value), str(exc.value)


def test_missing_data_is_a_tab_error_not_a_crash(tmp_path):
    spec = parse_layout_string('<demo><file id="a" path="nope.h5"/><panel type="zt" source="a"/></demo>',
                               str(tmp_path))
    assert any("not found" in e for e in spec["errors"])


def test_explorer_layout_for_plain_files(synthetic):
    data = os.path.join(os.path.dirname(synthetic), "data")
    one = sorted(glob.glob(os.path.join(data, "oneD", "*.h5")))
    spec = explorer_spec(one, dims=1)
    assert spec["sources"]["run"]["kind"] == "set" and len(spec["sources"]["run"]["members"]) == len(one)
    labels = [m["label"] for m in spec["sources"]["run"]["members"]]
    assert all("De=" in l for l in labels), labels             # labelled by what differs
    two = sorted(glob.glob(os.path.join(data, "twoD", "*.h5")))[:1]
    spec2 = explorer_spec(two, dims=2)
    assert any(p["type"] == "xsec" for r in spec2["rows"] for p in r["panels"])


def test_fourier_panel_options(tmp_path):
    ok = parse_layout_string('<demo><file id="a" path="x.h5"/><panel type="fourier" source="a" x-scale="0.03" x-offset="3"/></demo>',
                             str(tmp_path))
    p = ok["rows"][0]["panels"][0]
    assert (p["xscale"], p["xoffset"], p["z"], p["show_input"]) == (0.03, 3.0, "in", True)
    with pytest.raises(LayoutError, match="both x-scale and x-offset"):
        parse_layout_string('<demo><file id="a" path="x.h5"/><panel type="fourier" source="a" x-scale="0.03"/></demo>',
                            str(tmp_path))
