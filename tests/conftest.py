"""Shared fixtures for the xmds_visualiser tests.

    python -m pytest                                   # everything except the soak test, on synthetic data
    python -m pytest --layouts ~/Thesis/demos/layouts  # the same against real demo layouts
    python -m pytest -m soak --soak-minutes 20 --layouts ~/Thesis/demos/layouts
                                                       # a long presenter-style session

Screenshots and the soak log go to tests/artifacts/ (look through them after a change).
"""
import os
import re
import sys
import json
import time
import shutil
import socket
import subprocess
import urllib.request
import urllib.error

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(REPO, "tests", "artifacts")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from synth import make_dataset  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "browser: drives the page in a real (headless) browser")
    config.addinivalue_line("markers", "soak: long presenter-style session (run with -m soak)")
    os.makedirs(ARTIFACTS, exist_ok=True)


# ── data ────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    return make_dataset(str(root))


@pytest.fixture(scope="session")
def cache_home(tmp_path_factory):
    """Separate cache for synthetic runs, so tests never touch ~/.cache/xmds_visualiser."""
    return str(tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="session")
def layouts(request, synthetic):
    """The layouts folder under test: --layouts, or the synthetic one."""
    given = request.config.getoption("--layouts")
    return os.path.abspath(os.path.expanduser(given)) if given else synthetic


@pytest.fixture(scope="session")
def using_real_layouts(request):
    return request.config.getoption("--layouts") is not None


def copy_layouts(src, dst):
    """Copy a layouts folder for tests that save, keeping its data paths valid."""
    from xmds_visualiser.layout import layout_for_saving
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f.endswith(".xml"):
            with open(os.path.join(src, f), encoding="utf-8") as fh:
                text = fh.read()
            out = os.path.join(dst, f)
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(layout_for_saving(text, out, base_dir=src))
    return dst


# ── the server, as a real process ───────────────────────────────────────────────

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, args, log_path, env=None, port=None):
        self.port = port or free_port()
        self.stopped = False
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path
        env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""), **(env or {}))
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "xmds_visualiser", *args,
                                      "--port", str(self.port), "--host", "127.0.0.1"],
                                     stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=REPO)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited at start:\n{self.text()}")
            if "serving" in self.text():
                return
            time.sleep(0.2)
        raise RuntimeError(f"server did not start:\n{self.text()}")

    def text(self):
        with open(self.log_path) as fh:
            return fh.read()

    def alive(self):
        return self.proc.poll() is None

    def rss_mb(self):
        with open(f"/proc/{self.proc.pid}/status") as fh:
            return int(next(l for l in fh if l.startswith("VmRSS")).split()[1]) / 1024

    def get(self, path, timeout=300):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return r.status, r.headers, r.read()

    def json(self, path, timeout=300):
        return json.loads(self.get(path, timeout)[2])

    def post(self, path, obj, timeout=120):
        req = urllib.request.Request(self.url + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def status(self, path, method="GET", body=None):
        req = urllib.request.Request(self.url + path, data=body, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                r.read()
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def stop(self):
        self.stopped = True
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def check_healthy(self):
        """The server survived and logged no Python tracebacks."""
        assert self.stopped or self.alive(), f"the server died:\n{self.text()[-3000:]}"
        tb = [m.start() for m in re.finditer("Traceback", self.text())]
        assert not tb, f"the server logged a traceback:\n{self.text()[tb[0]:tb[0] + 3000]}"


@pytest.fixture(scope="session")
def start_server(tmp_path_factory, cache_home, using_real_layouts):
    """start_server(*args) -> a running Server; all are checked and stopped at the end."""
    servers = []

    def start(*args, env=None, port=None):
        log = str(tmp_path_factory.mktemp("server") / "server.log")
        e = dict(env or {})
        if not using_real_layouts:
            e.setdefault("XDG_CACHE_HOME", cache_home)
        s = Server(list(args), log, env=e, port=port)
        servers.append(s)
        return s
    yield start
    problems = []
    for s in servers:
        try:
            s.check_healthy()
        except AssertionError as exc:
            problems.append(str(exc))
        s.stop()
    assert not problems, "\n\n".join(problems)


@pytest.fixture(scope="session")
def server(start_server, layouts):
    """One server on the layouts under test, shared by the API and browser tests."""
    return start_server(layouts)


# ── the browser ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def browser(request):
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        b = p.chromium.launch(headless=not request.config.getoption("--headed"))
        yield b
        b.close()


class Page:
    """A browser page that records console errors and page errors."""

    def __init__(self, browser, url, width=1600, height=900):
        self.page = browser.new_page(viewport={"width": width, "height": height})
        self.errors = []
        self.page.on("console", lambda m: self.errors.append(f"console {m.type}: {m.text}")
                     if m.type in ("error",) else None)
        self.page.on("pageerror", lambda e: self.errors.append(f"page error: {e}"))
        self.dialogs, self.dialog_action = [], "accept"       # confirm() / alert() answers
        self.page.on("dialog", self._dialog)
        self.page.goto(url)
        self.page.wait_for_selector("#tabs button")

    def _dialog(self, d):
        self.dialogs.append(d.message)
        d.accept() if self.dialog_action == "accept" else d.dismiss()

    def panels(self, scope="#tab-host > .tab:not([hidden])"):
        return self.page.evaluate("""(scope) => [...document.querySelectorAll(scope + ' .panel')].map(p => ({
            title: (p.querySelector('.title') || {}).textContent || '',
            msg: (p.querySelector('.msg') || {}).textContent || '',
            err: !!p.querySelector('.msg.err'),
            text: p.classList.contains('text')}))""", scope)

    def wait_loaded(self, scope="#tab-host > .tab:not([hidden])", timeout=300):
        """Wait until every panel in scope has loaded (or shown an error); returns their states."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            st = self.panels(scope)
            if st and all(s["title"] or s["err"] or s["text"] for s in st) and \
                    not any(s["msg"].startswith(("loading", "computing")) for s in st):
                return st
            self.page.wait_for_timeout(200)
        raise AssertionError(f"panels still loading after {timeout} s: {self.panels(scope)}")

    def tab_count(self):
        return self.page.locator("#tabs button").count()

    def open_tab(self, i):
        self.page.locator("#tabs button").nth(i).click()
        return self.wait_loaded()

    def screenshot(self, name):
        self.page.screenshot(path=os.path.join(ARTIFACTS, name))

    def assert_clean(self):
        assert not self.errors, "browser errors:\n" + "\n".join(dict.fromkeys(self.errors))

    def close(self):
        self.page.close()


@pytest.fixture
def page(browser, server):
    pg = Page(browser, server.url + "/")
    yield pg
    pg.close()
