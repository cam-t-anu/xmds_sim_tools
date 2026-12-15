/* Layout builder: make or edit a demo layout interactively.
 *
 * The builder edits the layout's XML document directly (so anything written by hand
 * survives a round trip), shows a live preview rendered by the same Tab code as the
 * demos, and saves through the server, which tidies the XML and makes file paths
 * relative to the layout file.  Loaded after app.js and uses its helpers (h, Tab, ...).
 */
"use strict";

// ───────────────────────────── XML helpers ─────────────────────────────

const LINE_TYPES = new Set(["trace", "profile", "transverse"]);
const SOURCE_TAGS = new Set(["file", "fileset"]);
const NEW_LAYOUT = '<demo id="new-demo" title="New demo">\n  <settings scale="log" decades="6"/>\n</demo>\n';

const xKids = (el, tag) => [...el.children].filter(c => !tag || c.tagName === tag);
function xSet(el, k, v) {
  if (v == null || v === "" || v === false) el.removeAttribute(k);
  else el.setAttribute(k, v === true ? "true" : String(v));
}
const xGet = (el, k, d = "") => (el.hasAttribute(k) ? el.getAttribute(k) : d);
const slug = s => (s || "demo").toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "demo";
const dirname = p => (p || "").replace(/\/[^/]*$/, "") || "/";
const basename = p => (p || "").replace(/^.*\//, "");
const escAttr = v => v.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;").replace(/\n/g, "&#10;");

/* Readable XML: one element per line; elements with text content (description, text
   panels) are kept on one line so their HTML is not reflowed. */
function prettyXML(doc) {
  const ser = new XMLSerializer(), out = ['<?xml version="1.0" encoding="utf-8"?>'];
  const walk = (node, ind) => {
    if (node.nodeType === 8) { out.push(`${ind}<!--${node.nodeValue}-->`); return; }
    if (node.nodeType !== 1) return;
    const kids = [...node.childNodes];
    if (kids.some(k => (k.nodeType === 3 || k.nodeType === 4) && k.nodeValue.trim())) {
      out.push(ind + ser.serializeToString(node).replace(/\s*\n\s*/g, " "));
      return;
    }
    const attrs = [...node.attributes].map(a => ` ${a.name}="${escAttr(a.value)}"`).join("");
    const inner = kids.filter(k => k.nodeType === 1 || k.nodeType === 8);
    if (!inner.length) { out.push(`${ind}<${node.tagName}${attrs}/>`); return; }
    out.push(`${ind}<${node.tagName}${attrs}>`);
    inner.forEach(k => walk(k, ind + "  "));
    out.push(`${ind}</${node.tagName}>`);
  };
  [...doc.childNodes].forEach(n => walk(n, ""));
  return out.join("\n") + "\n";
}

/* inner HTML of an XML element (description, text panel), and the reverse */
function innerXML(el) {
  if (!el) return "";
  const ser = new XMLSerializer();
  return [...el.childNodes].map(n => (n.nodeType === 3 ? n.nodeValue : ser.serializeToString(n))).join("").trim();
}
function setInnerXML(el, html) {
  while (el.firstChild) el.removeChild(el.firstChild);
  const frag = new DOMParser().parseFromString(`<x>${html}</x>`, "application/xml");
  if (frag.getElementsByTagName("parsererror").length) { el.textContent = html; return false; }   // not well-formed: keep as text
  for (const n of [...frag.documentElement.childNodes]) el.appendChild(el.ownerDocument.importNode(n, true));
  return true;
}

async function postJSON(url, body) {
  const r = await fetchRetry(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

let BUILDER_N = 0;

// ───────────────────────────── the builder tab ─────────────────────────────

class BuilderTab {
  constructor(app, opts = {}) {
    this.app = app; this.schema = app.schema;
    this.isBuilder = true; this.closable = true;
    this.editId = opts.editId || null;               // the demo tab this edits (null: a new layout)
    this.path = opts.path || null;                   // its file, if it has one
    this.baseTitle = opts.editId ? opts.title : "New demo";
    this.info = { id: `builder-${++BUILDER_N}`, title: `✎ ${this.baseTitle}` };
    this.initialXML = opts.xml || NEW_LAYOUT;
    this.el = h("div", { class: "tab builder", hidden: true });
    this.started = false; this.dirty = false;
    this.selected = null;                            // the <panel> being edited
    this.open = { demo: !opts.xml, files: true, rows: true, panel: true, xml: false };
    this.knownParams = new Set();
    this.previewTab = null; this.previewGen = 0;
  }

  // ── lifecycle (the same interface as Tab) ──
  start() {
    if (this.started) return;
    this.started = true;
    if (!this.load(this.initialXML)) this.load(NEW_LAYOUT);
    this.side = h("aside", { class: "b-side" });
    this.errBox = h("div", { class: "errors b-err", hidden: true });
    this.previewHost = h("div", { class: "b-preview" });
    this.paramList = h("datalist", { id: `${this.info.id}-params` });
    this.zList = h("datalist", { id: `${this.info.id}-z` }, ["in", "out", "cursor"].map(v => h("option", { value: v })));
    this.el.replaceChildren(this.side, h("div", { class: "b-right" }, this.errBox, this.previewHost), this.paramList, this.zList);
    this.render();
    this.updatePreview();
  }
  stop() { if (this.previewTab) this.previewTab.stop(); }
  redraw() { if (this.previewTab) this.previewTab.redraw(); }
  key(e) { return this.previewTab ? this.previewTab.key(e) : false; }
  confirmClose() { return !this.dirty || confirm("Close the layout builder and lose the unsaved changes?"); }

  load(text) {
    const doc = new DOMParser().parseFromString(text, "application/xml");
    const err = doc.getElementsByTagName("parsererror")[0];
    if (err) { this.flash(`XML error: ${err.textContent.split("\n")[0]}`, true); return false; }
    if (doc.documentElement.tagName !== "demo") { this.flash("The root element must be <demo>.", true); return false; }
    const root = doc.documentElement;
    for (const p of xKids(root, "panel")) {         // a panel outside a row takes a whole row
      const row = doc.createElement("row");
      root.insertBefore(row, p);
      row.appendChild(p);
    }
    this.doc = doc;
    this.selected = null;
    return true;
  }

  get root() { return this.doc.documentElement; }
  sources() { return [...this.root.children].filter(c => SOURCE_TAGS.has(c.tagName)); }
  sourceIds(setsOnly = false) { return this.sources().filter(s => !setsOnly || s.tagName === "fileset").map(s => s.getAttribute("id")); }
  rows() { return xKids(this.root, "row"); }
  serialize() { return prettyXML(this.doc); }
  baseDir() { return this.path ? dirname(this.path) : this.schema.save_dir; }

  /* something changed: mark unsaved, redraw the sidebar if the structure changed, refresh the preview */
  touch(structural = false) {
    if (!this.dirty) { this.dirty = true; this.app.setTabTitle(this, `✎ ${this.baseTitle} •`); }
    if (structural) this.render();
    else if (this.xmlArea && this.open.xml) this.xmlArea.value = this.serialize();
    clearTimeout(this._pt);
    this._pt = setTimeout(() => this.updatePreview(), 450);
  }

  flash(msg, err = false) {
    if (!this.statusEl) return;
    this.statusEl.textContent = msg;
    this.statusEl.className = "b-status" + (err ? " err" : "");
  }

  // ── form controls bound to attributes ──
  field(label, input, hint) {
    return h("label", { class: "b-field", title: hint || null }, h("span", {}, label), input);
  }
  text(el, attr, opts = {}) {
    const inp = h("input", { type: "text", value: xGet(el, attr), placeholder: opts.placeholder || "", list: opts.list || null,
      oninput: e => { xSet(el, attr, e.target.value.trim()); if (opts.onInput) opts.onInput(e.target.value.trim()); this.touch(false); },
      onchange: () => { if (opts.structural) this.touch(true); } });
    return inp;
  }
  num(el, attr, opts = {}) {
    return h("input", { type: "number", step: opts.step || "any", value: xGet(el, attr), placeholder: opts.placeholder || "",
      oninput: e => { xSet(el, attr, e.target.value); this.touch(!!opts.structural); } });
  }
  choose(el, attr, options, opts = {}) {
    const cur = xGet(el, attr, (opts.default != null ? opts.default : ""));
    const sel = h("select", { onchange: e => {
      const v = e.target.value;
      xSet(el, attr, v === ((opts.default != null ? opts.default : "")) && opts.dropDefault !== false ? null : v);
      if (opts.onChange) opts.onChange(v);
      this.touch(opts.structural !== false);
    } }, options.map(([v, lab]) => h("option", { value: v, selected: v === cur }, lab)));
    return sel;
  }
  /* defaultOn: the attribute means "on" when absent, so unticking writes "false" */
  check(el, attr, defaultOn = false) {
    const on = defaultOn ? xGet(el, attr) !== "false" : xGet(el, attr) === "true";
    return h("input", { type: "checkbox", checked: on,
      onchange: e => {
        const v = e.target.checked;
        xSet(el, attr, defaultOn ? (v ? null : "false") : (v ? "true" : null));
        this.touch(false);
      } });
  }
  section(key, title, ...content) {
    const d = h("details", { class: "b-sec", open: this.open[key] !== false }, h("summary", {}, title), ...content);
    d.addEventListener("toggle", () => {
      this.open[key] = d.open;
      if (key === "xml" && d.open && this.xmlArea) this.xmlArea.value = this.serialize();
    });
    return d;
  }

  quantityOptions() { return Object.entries(this.schema.quantities).map(([q, info]) => [q, `${q} — ${info.label}`]); }
  levelOptions() { return [["tab", "follow the tab's level"], ...this.schema.levels.map(l => [l, `m_F = ${l}`])]; }

  // ── the sidebar ──
  render() {
    const keepScroll = this.side.scrollTop;
    this.side.replaceChildren(this.saveBar(), this.demoSection(), this.filesSection(), this.rowsSection(),
      this.panelSection(), this.xmlSection());
    this.side.scrollTop = keepScroll;
    this.updateParamList();
  }

  saveBar() {
    const deflt = this.path ? (dirname(this.path) === this.schema.save_dir ? basename(this.path) : this.path)
                            : `${slug(xGet(this.root, "title", "demo"))}.xml`;
    if (!this.fileInput) this.fileInput = h("input", { type: "text", value: deflt, title: "Relative to the layouts folder, or an absolute path",
                                                       oninput: () => { this._fileEdited = true; } });
    this.statusEl = this.statusEl || h("div", { class: "b-status" });
    return h("div", { class: "b-save" },
      h("div", { class: "b-row-line" },
        this.fileInput,
        h("button", { class: "primary", onclick: () => this.save() }, "Save"),
        h("button", { title: "Undo all changes since opening (or the last save)", onclick: () => this.revert() }, "Revert")),
      h("div", { class: "muted b-small" }, `Layouts folder: ${this.schema.save_dir}`),
      this.statusEl);
  }

  demoSection() {
    const r = this.root;
    let st = xKids(r, "settings")[0];
    if (!st) { st = this.doc.createElement("settings"); r.insertBefore(st, r.firstElementChild); }
    let desc = xKids(r, "description")[0];
    const descArea = h("textarea", { rows: 3, placeholder: "Shown above the panels. HTML such as <b>bold</b> or σ<sub>n</sub> is allowed." },
      innerXML(desc));
    descArea.addEventListener("input", () => {
      const v = descArea.value.trim();
      if (!v) { if (desc) { desc.remove(); desc = null; } }
      else {
        if (!desc) { desc = this.doc.createElement("description"); r.insertBefore(desc, r.firstElementChild); }
        setInnerXML(desc, v);
      }
      this.touch(false);
    });
    const idInput = this.text(r, "id", { placeholder: "used in the URL" });
    return this.section("demo", "Demo",
      this.field("Title", this.text(r, "title", { onInput: v => {
        this.baseTitle = v || "untitled"; this.app.setTabTitle(this, `✎ ${this.baseTitle} •`);
        if (!this.editId && (!r.getAttribute("id") || r.getAttribute("id") === this._autoId || r.getAttribute("id") === "new-demo")) {
          this._autoId = slug(v); r.setAttribute("id", this._autoId); idInput.value = this._autoId;
          if (!this.path && this.fileInput && !this._fileEdited) this.fileInput.value = `${this._autoId}.xml`;
        }
      } })),
      this.field("Id", idInput),
      this.field("Description", descArea),
      h("div", { class: "b-grid2" },
        this.field("Colours", this.choose(st, "scale", [["log", "log"], ["linear", "linear"]], { default: "log", structural: false })),
        this.field("Decades", this.num(st, "decades", { step: 1, placeholder: "6" })),
        this.field("Start t (µs)", this.num(st, "t", { placeholder: "brightest" })),
        this.field("Start z", this.text(st, "z", { placeholder: "brightest", list: this.zList.id })),
        this.field("m_F level", this.choose(st, "level", this.schema.levels.map(l => [l, l]), { default: "+1", structural: false })),
        this.field("Playback fps", this.num(st, "fps", { placeholder: "12" }))));
  }

  // ── files ──
  filesSection() {
    const cards = this.sources().map(s => this.sourceCard(s));
    return this.section("files", `Files (${cards.length})`,
      cards.length ? null : h("p", { class: "muted b-small" }, "Start by adding the runs this demo shows."),
      ...cards,
      h("button", { class: "b-add", onclick: () => new FolderBrowser(this).open() }, "📂 Add files from a folder…"));
  }

  sourceCard(s) {
    const id = s.getAttribute("id"), isSet = s.tagName === "fileset";
    const idInput = h("input", { type: "text", value: id, class: "b-id", title: "Id that panels refer to",
      onchange: e => this.renameSource(s, e.target.value.trim()) });
    const head = h("div", { class: "b-card-head" },
      h("span", { class: "b-badge" + (isSet ? " set" : "") }, isSet ? "fileset" : "file"), idInput,
      h("button", { class: "b-x", title: "Remove", onclick: () => this.removeSource(s) }, "×"));
    if (!isSet) {
      return h("div", { class: "b-card" }, head,
        this.field("Label", this.text(s, "label", { placeholder: id })),
        this.field("Path", this.text(s, "path", { structural: true })));
    }
    const others = this.sourceIds(true).filter(x => x !== id);
    const members = xKids(s, "member");
    const memberList = members.length ? h("div", { class: "b-members" }, members.map(m => h("div", { class: "b-member" },
      h("input", { type: "text", value: xGet(m, "label"), placeholder: basename(xGet(m, "path")),
        oninput: e => { xSet(m, "label", e.target.value.trim()); this.touch(false); } }),
      h("span", { class: "muted b-small b-ellipsis", title: xGet(m, "path") }, basename(xGet(m, "path"))),
      h("button", { class: "b-x", title: "Remove this file", onclick: () => { m.remove(); this.touch(true); } }, "×")))) : null;
    return h("div", { class: "b-card" }, head,
      this.field("Selector title", this.text(s, "title", { placeholder: id })),
      s.hasAttribute("glob") || !members.length ? this.field("Glob", this.text(s, "glob", { structural: true, placeholder: "folder/*.h5" })) : null,
      memberList,
      h("div", { class: "b-grid2" },
        this.field("Sort by", this.text(s, "sort", { list: this.paramList.id, placeholder: "file name" }), "a numeric filename parameter"),
        this.field("Start at", this.text(s, "select", { placeholder: "0" }), "index (negative counts from the end) or part of a file name"),
        this.field("Label", this.text(s, "label", { placeholder: "{name}" }), "{param}, {param*k:.2f}, {name}, {index}"),
        this.field("Follows", this.choose(s, "follow", [["", "— own selector —"], ...others.map(o => [o, o])], { default: "" }),
          "move with another fileset instead of having a selector"),
        this.field("Reverse", this.check(s, "reverse"))),
      h("button", { class: "b-add small", onclick: () => new FolderBrowser(this, s).open() }, "＋ add files to this set"));
  }

  renameSource(s, nid) {
    const old = s.getAttribute("id");
    if (!nid || nid === old) return this.render();
    if (this.sourceIds().includes(nid)) { this.flash(`Id '${nid}' is already used.`, true); return this.render(); }
    s.setAttribute("id", nid);
    for (const el of this.root.querySelectorAll("*")) {
      if (el.getAttribute("source") === old) el.setAttribute("source", nid);
      if (el.getAttribute("follow") === old) el.setAttribute("follow", nid);
    }
    this.touch(true);
  }

  removeSource(s) {
    const id = s.getAttribute("id");
    const users = [...this.root.querySelectorAll("panel, line, series")].filter(el => el.getAttribute("source") === id);
    if (users.length && !confirm(`${users.length} panel(s) or line(s) use '${id}'. Remove them too?`)) return;
    for (const el of users) el.remove();
    for (const p of this.root.querySelectorAll("panel")) {            // panels left without any line
      const t = p.getAttribute("type");
      if ((LINE_TYPES.has(t) && !xKids(p, "line").length && !p.hasAttribute("source")) ||
          (t === "sweep" && !xKids(p, "series").length && !p.hasAttribute("source"))) p.remove();
    }
    for (const r of this.rows()) if (!xKids(r, "panel").length) r.remove();
    for (const el of this.root.querySelectorAll("[follow]")) if (el.getAttribute("follow") === id) el.removeAttribute("follow");
    if (this.selected && !this.root.contains(this.selected)) this.selected = null;
    s.remove();
    this.touch(true);
  }

  newId(prefix) {
    const used = new Set(this.sourceIds());
    let n = 1;
    while (used.has(`${prefix}${n}`)) n++;
    return `${prefix}${n}`;
  }

  insertSource(el) {
    const firstRow = this.rows()[0];
    this.root.insertBefore(el, firstRow || null);
  }

  /* called by the folder browser */
  addFiles(files, how) {
    const created = [];
    if (how.mode === "set") {
      const s = this.doc.createElement("fileset");
      const id = this.newId("set");
      s.setAttribute("id", id);
      xSet(s, "title", how.title);
      xSet(s, "sort", how.sort);
      xSet(s, "label", how.label);
      if (how.glob) s.setAttribute("glob", how.glob);
      else for (const f of files) { const m = this.doc.createElement("member"); m.setAttribute("path", f.path); s.appendChild(m); }
      this.insertSource(s);
      created.push(s);
    } else if (how.mode === "into") {
      for (const f of files) { const m = this.doc.createElement("member"); m.setAttribute("path", f.path); how.set.appendChild(m); }
    } else {
      for (const f of files) {
        const el = this.doc.createElement("file");
        el.setAttribute("id", this.newId("f"));
        el.setAttribute("path", f.path);
        xSet(el, "label", how.labels ? how.labels(f) : "");
        this.insertSource(el);
        created.push(el);
      }
    }
    for (const p of how.params || []) this.knownParams.add(p);
    if (created.length && !this.rows().length) this.starterPanels(created[0].getAttribute("id"));
    this.touch(true);
  }

  /* a first layout so the preview has something to show */
  starterPanels(src) {
    const row1 = this.doc.createElement("row"), row2 = this.doc.createElement("row");
    const zt = (q) => { const p = this.doc.createElement("panel"); p.setAttribute("type", "zt"); p.setAttribute("source", src); p.setAttribute("quantity", q); return p; };
    row1.append(zt("E2"), zt("gs"));
    const tr = this.doc.createElement("panel");
    tr.setAttribute("type", "trace"); tr.setAttribute("title", "Probe in / out");
    for (const [z, lab] of [["in", "input"], ["out", "output"]]) {
      const l = this.doc.createElement("line");
      l.setAttribute("source", src); l.setAttribute("quantity", "E2"); l.setAttribute("z", z); l.setAttribute("label", lab);
      tr.appendChild(l);
    }
    const pr = this.doc.createElement("panel");
    pr.setAttribute("type", "profile"); pr.setAttribute("title", "Along z");
    for (const q of ["E2", "gs2"]) { const l = this.doc.createElement("line"); l.setAttribute("source", src); l.setAttribute("quantity", q); pr.appendChild(l); }
    row2.append(tr, pr);
    this.root.append(row1, row2);
    this.selected = null;
  }

  // ── rows and panels ──
  panelSummary(p) {
    const t = p.getAttribute("type") || "?";
    if (p.getAttribute("title")) return `${t}: ${p.getAttribute("title")}`;
    if (t === "text") return "text";
    if (LINE_TYPES.has(t)) {
      const ls = xKids(p, "line");
      const qs = [...new Set((ls.length ? ls : [p]).map(l => l.getAttribute("quantity") || this.schema.panel_types[t].quantity))];
      return `${t}: ${qs.join(", ")}`;
    }
    if (t === "sweep") return `sweep vs ${xGet(p, "x", "?")}`;
    return `${t}: ${xGet(p, "quantity", this.schema.panel_types[t] ? this.schema.panel_types[t].quantity : "")} · ${xGet(p, "source", "?")}`;
  }

  rowsSection() {
    const rows = this.rows();
    const blocks = rows.map((r, i) => {
      const chips = xKids(r, "panel").map((p, j, all) => h("div", { class: "b-chip" + (p === this.selected ? " on" : "") },
        h("button", { class: "b-chip-main", onclick: () => { this.selected = p; this.open.panel = true; this.render(); } }, this.panelSummary(p)),
        h("button", { class: "b-mini", title: "Move left", disabled: j === 0, onclick: () => { r.insertBefore(p, all[j - 1]); this.touch(true); } }, "◀"),
        h("button", { class: "b-mini", title: "Move right", disabled: j === all.length - 1, onclick: () => { r.insertBefore(all[j + 1], p); this.touch(true); } }, "▶"),
        h("button", { class: "b-mini b-x", title: "Delete panel", onclick: () => this.removePanel(p) }, "×")));
      return h("div", { class: "b-rowblock" },
        h("div", { class: "b-row-line" },
          h("b", {}, `Row ${i + 1}`),
          h("label", { class: "muted b-small" }, "height"), h("span", { class: "b-narrow" }, this.num(r, "height", { placeholder: "1" })),
          h("span", { style: "flex:1" }),
          h("button", { class: "b-mini", title: "Move row up", disabled: i === 0, onclick: () => { this.root.insertBefore(r, rows[i - 1]); this.touch(true); } }, "▲"),
          h("button", { class: "b-mini", title: "Move row down", disabled: i === rows.length - 1, onclick: () => { this.root.insertBefore(rows[i + 1], r); this.touch(true); } }, "▼"),
          h("button", { class: "b-mini b-x", title: "Delete row", onclick: () => {
            if (xKids(r, "panel").length && !confirm(`Delete row ${i + 1} and its panels?`)) return;
            if (this.selected && r.contains(this.selected)) this.selected = null;
            r.remove(); this.touch(true);
          } }, "×")),
        h("div", { class: "b-chips" }, chips,
          h("button", { class: "b-add small", onclick: () => this.addPanel(r) }, "＋ panel")));
    });
    return this.section("rows", `Panels (${this.root.querySelectorAll("panel").length})`,
      this.sources().length ? null : h("p", { class: "muted b-small" }, "Add files first."),
      ...blocks,
      h("button", { class: "b-add", onclick: () => { const r = this.doc.createElement("row"); this.root.appendChild(r); this.addPanel(r); } }, "＋ row"));
  }

  addPanel(row) {
    const p = this.doc.createElement("panel");
    p.setAttribute("type", "zt");
    const src = this.sourceIds()[0];
    if (src) p.setAttribute("source", src);
    p.setAttribute("quantity", "E2");
    row.appendChild(p);
    this.selected = p; this.open.panel = true;
    this.touch(true);
  }

  removePanel(p) {
    const r = p.parentNode;
    p.remove();
    if (r && r.tagName === "row" && !xKids(r, "panel").length) r.remove();
    if (this.selected === p) this.selected = null;
    this.touch(true);
  }

  /* move a panel's own source/quantity into a <line>/<series> child (equivalent XML) so lines can be edited */
  ensureLines(p) {
    const t = p.getAttribute("type"), tag = t === "sweep" ? "series" : "line";
    if (xKids(p, tag).length || !p.hasAttribute("source")) return;
    const l = this.doc.createElement(tag);
    for (const a of tag === "series" ? ["source", "label", "color"] : ["source", "quantity", "level", "label", "color"]) {
      if (p.hasAttribute(a)) { l.setAttribute(a, p.getAttribute(a)); p.removeAttribute(a); }
    }
    p.appendChild(l);
  }

  convertType(p, nt) {
    const ot = p.getAttribute("type");
    const first = xKids(p, "line")[0] || xKids(p, "series")[0];
    if ((nt === "zt" || nt === "xsec" || nt === "fourier") && first) {
      for (const a of ["source", "quantity", "level"]) if (first.hasAttribute(a)) p.setAttribute(a, first.getAttribute(a));
    }
    if (nt === "fourier") { p.removeAttribute("quantity"); p.removeAttribute("level"); }
    if (!(LINE_TYPES.has(ot) && LINE_TYPES.has(nt))) for (const c of [...p.children]) c.remove();
    if (nt === "text") { for (const a of ["source", "quantity", "level"]) p.removeAttribute(a); }
    if (nt === "sweep") {
      p.removeAttribute("quantity");
      const sets = this.sourceIds(true);
      const src = sets.includes(p.getAttribute("source")) ? p.getAttribute("source") : sets[0];
      p.removeAttribute("source");
      if (src) { const s = this.doc.createElement("series"); s.setAttribute("source", src); p.appendChild(s); }
      if (!p.hasAttribute("x")) { const prm = this.paramsOf(src)[0]; if (prm) p.setAttribute("x", prm); }
    }
    if ((nt === "zt" || nt === "xsec" || nt === "fourier" || LINE_TYPES.has(nt)) && !p.hasAttribute("source") && !first && this.sourceIds()[0])
      p.setAttribute("source", this.sourceIds()[0]);
    if ((nt === "zt" || nt === "xsec") && !p.hasAttribute("quantity")) p.setAttribute("quantity", this.schema.panel_types[nt].quantity);
    p.setAttribute("type", nt);
    if (LINE_TYPES.has(nt)) this.ensureLines(p);
  }

  panelSection() {
    const p = this.selected && this.root.contains(this.selected) ? this.selected : null;
    if (!p) return this.section("panel", "Selected panel", h("p", { class: "muted b-small" }, "Click a panel above to edit it."));
    const t = p.getAttribute("type");
    const typeSel = h("select", { onchange: e => { this.convertType(p, e.target.value); this.touch(true); } },
      Object.keys(this.schema.panel_types).map(k => h("option", { value: k, selected: k === t }, k)));
    const common = [
      this.field("Type", typeSel),
      this.field("Title", this.text(p, "title", { placeholder: "automatic", onInput: () => this.refreshChips() })),
      h("div", { class: "b-grid2" },
        this.field("Width", this.num(p, "width", { placeholder: "1" })),
        t !== "text" && t !== "sweep" ? this.field("Colour scale", this.choose(p, "scale", [["", "tab's"], ["log", "log"], ["linear", "linear"]], { default: "", structural: false })) : null,
        t === "zt" || t === "xsec" ? this.field("Colour map", this.choose(p, "cmap", [["", "default"], ...this.schema.cmaps.map(c => [c, c])], { default: "", structural: false })) : null),
    ];
    const srcOpts = (sets) => [...(sets ? this.sourceIds(true) : this.sourceIds())].map(s => [s, s]);
    let specific = [];
    if (t === "zt" || t === "xsec") {
      specific = [
        this.field("Source", this.choose(p, "source", srcOpts(false), { dropDefault: false })),
        this.field("Quantity", this.choose(p, "quantity", this.quantityOptions(), { default: this.schema.panel_types[t].quantity, dropDefault: false })),
        this.field("m_F level", this.choose(p, "level", this.levelOptions(), { default: "tab" })),
        t === "xsec" ? this.field("Colour range", this.choose(p, "range", [["global", "whole run"], ["frame", "each frame"]], { default: "global" })) : null];
    } else if (LINE_TYPES.has(t)) {
      this.ensureLines(p);
      specific = [
        h("div", { class: "b-grid2" },
          t !== "profile" ? this.field("z (default)", this.text(p, "z", { placeholder: "out", list: this.zList.id })) : null,
          t === "transverse" ? this.field("Time", this.choose(p, "t", [["cursor", "at the cursor"], ["integrate", "integrated"]], { default: "cursor" })) : null,
          t === "transverse" && xGet(p, "t") === "integrate" ? this.field("From (µs)", this.text(p, "from", { placeholder: "recall" })) : null,
          t === "transverse" && xGet(p, "t") === "integrate" ? this.field("To (µs)", this.text(p, "to", { placeholder: "end" })) : null,
          this.field("Normalise", this.choose(p, "normalise", [["none", "no"], ["peak", "each to its peak"]], { default: "none", structural: false })),
          this.field("Log y axis", this.check(p, "y-log"))),
        this.linesEditor(p, t)];
    } else if (t === "sweep") {
      this.ensureLines(p);
      specific = [
        h("div", { class: "b-grid2" },
          this.field("x parameter", this.text(p, "x", { list: this.paramList.id, placeholder: "e.g. De" })),
          this.field("x scale", this.num(p, "x-scale", { placeholder: "1" }), "multiplies the parameter"),
          this.field("x label", this.text(p, "x-label", { placeholder: "parameter name" })),
          this.field("Log x axis", this.check(p, "x-log")),
          this.field("Input ends (µs)", this.num(p, "in-end", { placeholder: "auto" }), "fixed efficiency window; empty = auto-detect"),
          this.field("Output starts (µs)", this.num(p, "out-start", { placeholder: "auto" }), "fixed efficiency window; empty = auto-detect")),
        this.seriesEditor(p)];
    } else if (t === "fourier") {
      specific = [
        this.field("Source", this.choose(p, "source", srcOpts(false), { dropDefault: false })),
        h("div", { class: "b-grid2" },
          this.field("Spectrum at z", this.text(p, "z", { placeholder: "in", list: this.zList.id }), "where the input's spectrum is taken"),
          this.field("Show input", this.check(p, "show-input", true)),
          this.field("x-scale (µs/MHz)", this.num(p, "x-scale", { placeholder: "fit" }), "t = f × x-scale + x-offset; leave both empty to fit automatically"),
          this.field("x-offset (µs)", this.num(p, "x-offset", { placeholder: "fit" })))];
    } else if (t === "text") {
      const area = h("textarea", { rows: 5, placeholder: "HTML allowed" }, innerXML(p));
      area.addEventListener("input", () => { setInnerXML(p, area.value); this.touch(false); });
      specific = [this.field("Content", area)];
    }
    const rows = this.rows(), myRow = p.parentNode, ri = rows.indexOf(myRow);
    const moveRow = this.field("Row", h("select", { onchange: e => {
      const v = e.target.value;
      let dest = v === "new" ? null : rows[+v];
      if (!dest) { dest = this.doc.createElement("row"); this.root.appendChild(dest); }
      dest.appendChild(p);
      if (!xKids(myRow, "panel").length) myRow.remove();
      this.touch(true);
    } }, rows.map((r, i) => h("option", { value: i, selected: i === ri }, `row ${i + 1}`)), h("option", { value: "new" }, "a new row")));
    return this.section("panel", "Selected panel", ...common, ...specific,
      h("div", { class: "b-row-line" }, moveRow,
        h("button", { onclick: () => { const c = p.cloneNode(true); p.after(c); this.selected = c; this.touch(true); } }, "Duplicate"),
        h("button", { class: "b-x", onclick: () => this.removePanel(p) }, "Delete")));
  }

  refreshChips() {
    for (const chip of this.side.querySelectorAll(".b-chip.on .b-chip-main")) chip.textContent = this.panelSummary(this.selected);
  }

  linesEditor(p, t) {
    const lines = xKids(p, "line");
    const rows = lines.map((l, i) => h("div", { class: "b-line" },
      h("div", { class: "b-line-head" }, h("b", {}, `Line ${i + 1}`), h("span", { style: "flex:1" }),
        h("button", { class: "b-mini b-x", title: "Remove line", disabled: lines.length < 2, onclick: () => { l.remove(); this.touch(true); } }, "×")),
      h("div", { class: "b-grid2" },
        this.field("Source", this.choose(l, "source", this.sourceIds().map(s => [s, s]), { dropDefault: false })),
        this.field("Quantity", this.choose(l, "quantity", this.quantityOptions(), { default: this.schema.panel_types[t].quantity, dropDefault: false })),
        this.field("m_F level", this.choose(l, "level", this.levelOptions(), { default: "tab" })),
        t !== "profile" ? this.field("z", this.text(l, "z", { placeholder: xGet(p, "z", "out"), list: this.zList.id })) : null,
        this.field("Label", this.text(l, "label", { placeholder: "automatic" })),
        this.field("Colour", this.text(l, "color", { placeholder: "automatic" })),
        this.field("Dashed", this.check(l, "dash")))));
    return h("div", { class: "b-lines" }, rows,
      h("button", { class: "b-add small", onclick: () => {
        const last = lines[lines.length - 1], l = this.doc.createElement("line");
        if (last) {
          for (const a of ["source", "quantity", "level"]) if (last.hasAttribute(a)) l.setAttribute(a, last.getAttribute(a));
        } else if (this.sourceIds()[0]) {
          l.setAttribute("source", this.sourceIds()[0]);
        }
        p.appendChild(l); this.touch(true);
      } }, "＋ line"));
  }

  seriesEditor(p) {
    const series = xKids(p, "series"), sets = this.sourceIds(true);
    if (!sets.length) return h("p", { class: "muted b-small" }, "A sweep plots a fileset: add one under Files.");
    const rows = series.map((s, i) => h("div", { class: "b-line" },
      h("div", { class: "b-line-head" }, h("b", {}, `Series ${i + 1}`), h("span", { style: "flex:1" }),
        h("button", { class: "b-mini b-x", disabled: series.length < 2, onclick: () => { s.remove(); this.touch(true); } }, "×")),
      h("div", { class: "b-grid2" },
        this.field("Fileset", this.choose(s, "source", sets.map(x => [x, x]), { dropDefault: false })),
        this.field("Label", this.text(s, "label", { placeholder: "fileset title" })),
        this.field("Colour", this.text(s, "color", { placeholder: "automatic" })),
        this.field("Dashed", this.check(s, "dash")))));
    return h("div", { class: "b-lines" }, rows,
      h("button", { class: "b-add small", onclick: () => {
        const s = this.doc.createElement("series"); s.setAttribute("source", sets[0]); p.appendChild(s); this.touch(true);
      } }, "＋ series"));
  }

  xmlSection() {
    this.xmlArea = h("textarea", { class: "b-xml", rows: 16, spellcheck: "false" }, this.open.xml ? this.serialize() : "");
    return this.section("xml", "XML",
      h("p", { class: "muted b-small" }, "Edit directly if you like, then apply. Saving tidies the indentation and makes paths relative to the layout file."),
      this.xmlArea,
      h("button", { onclick: () => {
        if (this.load(this.xmlArea.value)) { this.flash("XML applied."); this.touch(true); }
      } }, "Apply XML"));
  }

  // ── parameters (for the "sort by" and "x parameter" suggestions) ──
  paramsOf(setId) {
    const spec = this.previewTab && this.previewTab.spec;
    if (!spec || !spec.sources[setId]) return [...this.knownParams];
    const ms = spec.sources[setId].members.map(m => spec.files[m.key]).filter(Boolean);
    const keys = [...new Set(ms.flatMap(f => Object.keys(f.params)))];
    return keys.filter(k => new Set(ms.map(f => f.params[k])).size > 1);
  }
  updateParamList() {
    const spec = this.previewTab && this.previewTab.spec;
    const ps = new Set(this.knownParams);
    if (spec) for (const f of Object.values(spec.files || {})) for (const k of Object.keys(f.params || {})) ps.add(k);
    this.paramList.replaceChildren(...[...ps].sort().map(p => h("option", { value: p })));
  }

  // ── preview, save, revert ──
  async updatePreview() {
    if (!this.rows().length || !this.sources().length) {
      this.errBox.hidden = true;
      if (this.previewTab) { this.previewTab.stop(); this.previewTab = null; }
      this.previewHost.replaceChildren(h("div", { class: "b-placeholder" },
        h("h2", {}, this.sources().length ? "Add a panel" : "Add some files"),
        h("p", {}, this.sources().length ? "Use ＋ row / ＋ panel on the left."
          : "Use “📂 Add files from a folder…” on the left to pick the runs to show. A first set of panels is added for you, then change them as you like.")));
      return;
    }
    const gen = ++this.previewGen;
    let res;
    try {
      res = await postJSON("/api/preview", { xml: this.serialize(), base: this.baseDir() });
    } catch (e) {
      if (gen !== this.previewGen) return;
      this.errBox.replaceChildren(h("div", {}, "⚠ " + e.message), h("div", { class: "muted b-small" }, "The preview shows the last version that worked."));
      this.errBox.hidden = false;
      return;
    }
    if (gen !== this.previewGen) return;
    this.errBox.hidden = true;
    const restore = this.previewTab ? this.previewTab.state() : null;
    const tab = new Tab(this.app, { id: res.id, title: "" }, 0, { embedded: true, restore });
    tab.el.hidden = false;
    if (this.previewTab) this.previewTab.stop();
    this.previewHost.replaceChildren(tab.el);
    this.previewTab = tab;
    await tab.start();
    if (gen === this.previewGen) this.updateParamList();
  }

  async save(overwrite = false) {
    const filename = this.fileInput.value.trim();
    if (!filename) { this.flash("Give the layout a file name.", true); return; }
    if (!this.rows().length) { this.flash("Add at least one panel before saving.", true); return; }
    this.flash("saving…");
    let res;
    try {
      res = await postJSON("/api/save", { xml: this.serialize(), filename, overwrite, replace: this.editId, base: this.baseDir() });
    } catch (e) { this.flash(e.message, true); return; }
    if (res.exists) {
      if (confirm(`${res.exists} already exists. Replace it?`)) return this.save(true);
      this.flash("Not saved.", true);
      return;
    }
    const replaced = this.editId;
    this.editId = res.id; this.path = res.path;
    this.dirty = false;
    this.baseTitle = res.title;
    this.app.setTabTitle(this, `✎ ${res.title}`);
    // continue from what was written (paths are now relative to the file)
    try {
      const x = await getJSON(`/api/xml?id=${encodeURIComponent(res.id)}`);
      this.initialXML = x.xml;
      const sel = this.selected ? [...this.root.querySelectorAll("panel")].indexOf(this.selected) : -1;
      if (this.load(x.xml) && sel >= 0) this.selected = this.root.querySelectorAll("panel")[sel] || null;
      this.render();
    } catch (e) { /* keep editing the current document */ }
    this.app.saved(this, res, replaced);
    this.flash(`Saved ${res.path}`);
  }

  revert() {
    if (this.dirty && !confirm("Undo all changes since this layout was opened or last saved?")) return;
    if (this.load(this.initialXML)) {
      this.dirty = false;
      this.app.setTabTitle(this, `✎ ${this.baseTitle}`);
      this.render();
      this.updatePreview();
      this.flash("Reverted.");
    }
  }
}

// ───────────────────────────── folder browser ─────────────────────────────

class FolderBrowser {
  /* into: a <fileset> element to add members to, or null to add new files / a new fileset */
  constructor(builder, into = null) {
    this.b = builder; this.into = into;
    this.picked = new Set();
  }

  open() {
    this.pathInput = h("input", { type: "text", class: "b-path", onkeydown: e => { if (e.key === "Enter") this.go(e.target.value); } });
    this.body = h("div", { class: "b-browse-body" }, "loading…");
    this.foot = h("div", { class: "b-browse-foot" });
    this.box = h("div", { class: "b-modal-box" },
      h("div", { class: "b-row-line" }, h("b", {}, this.into ? `Add files to '${this.into.getAttribute("id")}'` : "Add files"),
        h("span", { style: "flex:1" }), h("button", { class: "b-x", onclick: () => this.close() }, "×")),
      h("div", { class: "b-row-line" },
        this.upBtn = h("button", { title: "Parent folder", onclick: () => this.data && this.data.parent && this.go(this.data.parent) }, "↑"),
        this.pathInput, h("button", { onclick: () => this.go(this.pathInput.value) }, "Go")),
      this.body, this.foot);
    this.el = h("div", { class: "b-modal", onclick: e => { if (e.target === this.el) this.close(); } }, this.box);
    this._esc = e => { if (e.key === "Escape") this.close(); };
    document.addEventListener("keydown", this._esc);
    document.body.append(this.el);
    let start = null;
    try { start = localStorage.getItem("xmds-vis-browse"); } catch (e) { /* ignore */ }
    if (this.into) {
      const any = xKids(this.into, "member")[0];
      const g = this.into.getAttribute("glob");
      const ref = any ? any.getAttribute("path") : g;
      if (ref) start = ref.startsWith("/") ? dirname(ref) : `${this.b.baseDir()}/${dirname(ref)}`;
    }
    this.go(start || this.b.baseDir());
  }

  close() { document.removeEventListener("keydown", this._esc); this.el.remove(); }

  async go(path) {
    const n = this._req = (this._req || 0) + 1;          // only the latest request counts
    let data;
    try {
      data = await getJSON(`/api/browse?path=${encodeURIComponent(path || "")}`);
    } catch (e) {
      if (n === this._req) this.body.replaceChildren(h("div", { class: "errors" }, e.message));
      return;
    }
    if (n !== this._req) return;
    this.data = data;
    try { localStorage.setItem("xmds-vis-browse", this.data.path); } catch (e) { /* ignore */ }
    this.picked = new Set();
    this.pathInput.value = this.data.path;
    this.upBtn.disabled = !this.data.parent;
    this.render();
  }

  render() {
    const d = this.data;
    const dirs = d.dirs.map(x => h("button", { class: "b-dir", onclick: () => this.go(`${d.path}/${x.name}`) },
      `📁 ${x.name}`, x.h5 ? h("span", { class: "muted" }, `  ${x.h5} .h5`) : null));
    const vary = d.varying.slice(0, 6);
    const all = h("input", { type: "checkbox", title: "Select all",
      onchange: e => { d.files.forEach(f => (e.target.checked ? this.picked.add(f.path) : this.picked.delete(f.path))); this.render(); } });
    all.checked = d.files.length > 0 && this.picked.size === d.files.length;
    const table = d.files.length ? h("table", { class: "b-files" },
      h("thead", {}, h("tr", {}, h("th", {}, all), h("th", {}, "file"), ...vary.map(k => h("th", {}, k)), h("th", {}, "MB"))),
      h("tbody", {}, d.files.map(f => {
        const cb = h("input", { type: "checkbox", checked: this.picked.has(f.path),
          onchange: e => { (e.target.checked ? this.picked.add(f.path) : this.picked.delete(f.path)); this.renderFoot(); all.checked = this.picked.size === d.files.length; } });
        return h("tr", { onclick: e => { if (e.target.tagName !== "INPUT") { cb.checked = !cb.checked; cb.dispatchEvent(new Event("change")); } } },
          h("td", {}, cb), h("td", { class: "b-ellipsis", title: f.name }, f.name),
          ...vary.map(k => h("td", {}, (f.params[k] != null ? f.params[k] : ""))), h("td", {}, (f.size / 1e6).toFixed(0)));
      }))) : h("p", { class: "muted" }, "No .h5 files in this folder.");
    this.body.replaceChildren(...[dirs.length ? h("div", { class: "b-dirs" }, dirs) : null, table].filter(Boolean));
    this.renderFoot();
  }

  renderFoot() {
    const d = this.data, files = d.files.filter(f => this.picked.has(f.path)), n = files.length;
    const vary = d.varying;
    if (this.into) {
      this.foot.replaceChildren(h("button", { class: "primary", disabled: !n, onclick: () => {
        this.b.addFiles(files, { mode: "into", set: this.into, params: vary }); this.close();
      } }, `Add ${n} file${n === 1 ? "" : "s"} to '${this.into.getAttribute("id")}'`));
      return;
    }
    const sort = h("select", {}, h("option", { value: "" }, "file name"), vary.map(k => h("option", { value: k, selected: k === vary[0] }, k)));
    const label = h("input", { type: "text", value: vary[0] ? `${vary[0]} = {${vary[0]}}` : "{name}", title: "{param}, {param*k:.2f}, {name}, {index}" });
    sort.onchange = () => { label.value = sort.value ? `${sort.value} = {${sort.value}}` : "{name}"; };
    const nice = basename(d.path).replace(/^\d+[_\- ]*/, "").replace(/[_\-]+/g, " ").trim();
    const title = h("input", { type: "text", value: nice ? nice[0].toUpperCase() + nice.slice(1) : "Run", title: "Label of the selector in the toolbar" });
    const glob = h("input", { type: "checkbox", checked: n === d.files.length && n > 1 });
    const labelOf = f => vary.filter(k => k in f.params).map(k => `${k}=${f.params[k]}`).join(" ");
    this.foot.replaceChildren(
      h("div", { class: "muted b-small" }, `${n} of ${d.files.length} selected` + (vary.length ? ` · they differ in ${vary.join(", ")}` : "")),
      h("div", { class: "b-browse-opts" },
        h("div", { class: "b-grid3" },
          this.b.field("Selector title", title), this.b.field("Sort by", sort), this.b.field("Label", label)),
        h("label", { class: "b-small" }, glob, " use every .h5 in this folder (a glob, so new runs appear automatically)"),
        h("div", { class: "b-row-line" },
          h("button", { class: "primary", disabled: n < 1, title: "One selector steps through these runs", onclick: () => {
            this.b.addFiles(files, { mode: "set", title: title.value.trim(), sort: sort.value, label: label.value.trim(),
              glob: glob.checked ? `${d.path}/*.h5` : null, params: vary });
            this.close();
          } }, `Add as a fileset (${n})`),
          h("button", { disabled: n < 1, title: "Each run gets its own id, e.g. to compare two side by side", onclick: () => {
            this.b.addFiles(files, { mode: "files", labels: labelOf, params: vary });
            this.close();
          } }, `Add as ${n} separate file${n === 1 ? "" : "s"}`))));
  }
}
