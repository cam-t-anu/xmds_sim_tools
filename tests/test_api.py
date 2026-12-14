"""The server's HTTP API: every panel's data, abuse, disconnects, load, the memory cap and the
layout builder endpoints.  The session fixture fails the run if the server dies or logs a
traceback at any point."""
import os
import json
import random
import socket
import threading
import urllib.parse

import numpy as np
import pytest

from synth import ONE_D, TWO_D

Q = urllib.parse.quote


def demos(server):
    return [server.json(f"/api/demo?id={Q(d['id'])}") for d in server.json("/api/demos")["demos"]]


def panel_lines(p):
    if p["type"] in ("zt", "xsec"):
        return [dict(source=p["source"], quantity=p["quantity"], level=p["level"])]
    return p.get("lines", [])


def level_of(spec, line):
    lv = line.get("level", "tab")
    return spec["settings"]["level"] if lv == "tab" else lv


def array(server, path):
    status, headers, body = server.get(path)
    shape = tuple(int(x) for x in headers["X-Shape"].split(",") if x)
    a = np.frombuffer(body, dtype="<f4")
    assert a.size == int(np.prod(shape)), path
    return a.reshape(shape), headers


def test_tabs_and_health(server):
    d = server.json("/api/demos")
    assert d["demos"], "no tabs"
    assert {"panel_types", "quantities", "levels", "save_dir"} <= set(d["schema"])
    h = server.json("/api/health")
    assert h["ok"] and h["tabs"] == len(d["demos"])
    cm = server.json("/api/colormaps")
    assert all(len(v) == 768 for v in cm.values()) and "viridis" in cm


def test_every_panel_gets_its_data_for_every_file(server):
    """What each panel asks for, for every file it can show (every fileset member)."""
    for spec in demos(server):
        assert not spec["errors"], f"{spec['title']}: {spec['errors']}"
        for row in spec["rows"]:
            for p in row["panels"]:
                if p["type"] == "text":
                    continue
                for line in panel_lines(p):
                    for m in spec["sources"][line["source"]]["members"]:
                        meta = spec["files"][m["key"]]
                        key = m["key"]
                        if p["type"] == "sweep":
                            win = "".join(f"&{k}={line[k]}" for k in ("in_end", "out_start") if line.get(k) is not None)
                            e = server.json(f"/api/efficiency?key={key}{win}")
                            assert 0 <= e["efficiency"] < 1.5, (spec["title"], m["name"], e)
                            continue
                        lv = level_of(spec, line)
                        q = line["quantity"]
                        qinfo = spec["quantities"][q]
                        if qinfo["src"] in ("gs", "ge") and lv not in meta["levels"]:
                            continue                           # the page says "not in this file"
                        where = f"{spec['title']} / {p['type']} / {q} / {m['name']}"
                        if p["type"] == "xsec":
                            for ti in (0, meta["nt"] // 2, meta["nt"] - 1):
                                a, hd = array(server, f"/api/plane?key={key}&q={q}&level={Q(lv)}&ti={ti}&zi=0")
                                assert a.ndim == 2, where
                        elif p["type"] == "transverse":
                            zi = meta["nz"] - 1
                            if line.get("t") == "integrate":
                                a, hd = array(server, f"/api/transverse?key={key}&q={q}&level={Q(lv)}&zi={zi}&window=recall")
                            else:
                                a, hd = array(server, f"/api/transverse?key={key}&q={q}&level={Q(lv)}&zi={zi}&ti={meta['nt'] // 2}")
                            assert a.shape == (len(meta["trans"][0]["values"]),), where
                        else:
                            a, hd = array(server, f"/api/zt?key={key}&q={q}&level={Q(lv)}")
                            assert a.shape == (meta["nt"], meta["nz"]), where
                            if qinfo["kind"] != "phase":
                                assert np.isfinite(a).all(), where


def test_efficiencies_match_the_known_answers(server, using_real_layouts):
    if using_real_layouts:
        pytest.skip("the known answers are for the synthetic runs")
    for spec in demos(server):
        for src in spec["sources"].values():
            for m in src["members"]:
                expected = float(spec["files"][m["key"]]["params"]["eff"])
                got = server.json(f"/api/efficiency?key={m['key']}")["efficiency"]
                assert got == pytest.approx(expected, rel=0.01), m["name"]


BAD_GETS = [
    ("/api/nope", 400), ("/api/zt", 400), ("/api/zt?key=deadbeef0000&q=E2", 400),
    ("/api/demo?id=missing", 400), ("/api/xml?id=missing", 400), ("/nothing-here", 404),
    ("/static/../server.py", 404), ("/static/%2e%2e/server.py", 404), ("/static/nope.js", 404),
    ("/api/efficiency", 400), ("/api/browse?path=/etc", 400), ("/api/browse?path=/no/such/folder", 400),
]


def test_bad_requests_get_errors_not_crashes(server):
    for path, code in BAD_GETS:
        assert server.status(path) == code, path
    spec = demos(server)[0]
    key = next(iter(spec["files"]))
    meta = spec["files"][key]
    for path in [f"/api/zt?key={key}&q=bogus", f"/api/zt?key={key}&q=E2&level=5",
                 f"/api/plane?key={key}&q=Eabs&ti=abc", f"/api/plane?key={key}&q=Eabs&ti=-5&zi=0",
                 f"/api/plane?key={key}&q=Eabs&ti={10**9}&zi=0",
                 f"/api/transverse?key={key}&q=Eabs&zi={meta['nz'] + 10}&ti=0",
                 f"/api/transverse?key={key}&q=Eabs&zi=0&t0=nan&t1=x",
                 f"/api/efficiency?key={key}&in_end=abc", f"/api/zt?key={key}&q=E2&level=" + "x" * 5000]:
        assert server.status(path) in (400, 404), path
    for body in [b"not json", b"{}", json.dumps({"xml": "<demo"}).encode(), json.dumps({"xml": 5}).encode()]:
        assert server.status("/api/preview", "POST", body) == 400
    assert server.status("/api/save", "POST", b"[]") == 400
    assert server.status("/api/unknown", "POST", b"{}") == 404
    assert server.json("/api/health")["ok"]


def test_clients_that_hang_up(server):
    """Requests abandoned half way (closing a tab mid-load) must not upset the server."""
    spec = demos(server)[0]
    key = next(iter(spec["files"]))
    host, port = "127.0.0.1", int(server.url.rsplit(":", 1)[1])
    for i in range(40):
        s = socket.create_connection((host, port), timeout=10)
        s.sendall(f"GET /api/zt?key={key}&q={'E2' if i % 2 else 'Eabs'}&level=%2B1 HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        if i % 3 == 0:
            s.recv(100)                                   # read a little, then hang up
        s.close()
    for i in range(10):                                   # half-sent requests
        s = socket.create_connection((host, port), timeout=10)
        s.sendall(b"GET /api/zt?key=")
        s.close()
    assert server.json("/api/health")["ok"]


def test_many_requests_at_once(server):
    """16 clients firing a mix of requests, as several panels and tabs loading together do."""
    specs = demos(server)
    jobs = []
    for spec in specs:
        for key, meta in spec["files"].items():
            jobs += [f"/api/zt?key={key}&q=E2&level=%2B1", f"/api/efficiency?key={key}",
                     f"/api/demo?id={Q(spec['id'])}"]
            if meta["dim"] > 1:
                jobs += [f"/api/plane?key={key}&q=Eabs&level=%2B1&ti={random.randrange(meta['nt'])}&zi=0"
                         for _ in range(4)]
    random.seed(1)
    errors = []

    def worker():
        for _ in range(40):
            path = random.choice(jobs)
            try:
                status, _h, _b = server.get(path, timeout=600)
                if status != 200:
                    errors.append((path, status))
            except Exception as exc:            # noqa: BLE001
                errors.append((path, repr(exc)))
    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:5]


def test_memory_cap(start_server, layouts):
    """With a tiny cap the server closes files it is not using, keeps answering, and stays small."""
    s = start_server(layouts, "--max-memory", "20")
    for spec in demos(s):
        for key in spec["files"]:
            s.get(f"/api/zt?key={key}&q=E2&level=%2B1")
            s.get(f"/api/zt?key={key}&q=gs&level=%2B1")
        h = s.json("/api/health")
        biggest = max(m["nt"] * m["nz"] * 4 * 13 / 1e6 for m in spec["files"].values())
        assert h["cached_mb"] <= 20 + biggest + 1, h
    # and a file that was closed is reopened correctly
    spec = demos(s)[0]
    key = next(iter(spec["files"]))
    a, _ = array(s, f"/api/zt?key={key}&q=E2&level=%2B1")
    assert a.shape == (spec["files"][key]["nt"], spec["files"][key]["nz"])


def test_builder_endpoints(start_server, layouts, tmp_path):
    from conftest import copy_layouts
    lay = copy_layouts(layouts, str(tmp_path / "layouts"))
    s = start_server(lay, "--layouts-dir", lay)
    first = sorted(f for f in os.listdir(lay) if f.endswith(".xml"))[0]
    tabs = s.json("/api/demos")["demos"]
    x = s.json(f"/api/xml?id={Q(tabs[0]['id'])}")
    assert x["path"].endswith(first) and "<demo" in x["xml"]
    # preview: valid and invalid
    code, r = s.post("/api/preview", {"xml": x["xml"], "base": lay})
    assert code == 200 and r["id"].startswith("draft-")
    assert s.json(f"/api/demo?id={r['id']}")["rows"]
    code, r = s.post("/api/preview", {"xml": "<demo><panel type='zt' source='nope'/></demo>"})
    assert code == 400 and "source 'nope'" in r["error"]
    # save: new file, conflict, overwrite, outside the allowed folders
    code, r = s.post("/api/save", {"xml": x["xml"].replace(tabs[0]["id"], "copy-test"), "filename": "copy_test.xml", "base": lay})
    assert code == 200 and os.path.isfile(os.path.join(lay, "copy_test.xml")), r
    assert len(s.json("/api/demos")["demos"]) == len(tabs) + 1
    code, r = s.post("/api/save", {"xml": x["xml"], "filename": "copy_test.xml", "base": lay})
    assert code == 200 and r.get("exists")
    code, r = s.post("/api/save", {"xml": x["xml"], "filename": "copy_test.xml", "overwrite": True, "base": lay})
    assert code == 200 and r.get("id")
    code, r = s.post("/api/save", {"xml": x["xml"], "filename": "/etc/evil.xml"})
    assert code == 400
    code, r = s.post("/api/save", {"xml": "<demo>", "filename": "broken.xml"})
    assert code == 400 and not os.path.exists(os.path.join(lay, "broken.xml"))
    # editing a tab in place keeps its position and file
    code, r = s.post("/api/save", {"xml": x["xml"].replace("<demo ", "<demo data-edited='1' ", 1), "filename": first,
                                   "replace": tabs[0]["id"], "base": lay})
    assert code == 200 and s.json("/api/demos")["demos"][0]["path"] == os.path.join(lay, first)
    # the folder browser
    b = s.json(f"/api/browse?path={Q(lay)}")
    assert b["path"] == lay and not b["files"]
    many = [len(s.json("/api/demos")["demos"]) for _ in range(3)]
    assert len(set(many)) == 1
    for i in range(60):                                   # many drafts: kept bounded
        s.post("/api/preview", {"xml": x["xml"], "base": lay})
    assert s.json("/api/health")["drafts"] <= 30
