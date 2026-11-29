#!/usr/bin/env python3
"""Compose a Google Docs tab from blocks: a text batch, then an image batch.

The spec is JSON::

    {"tab": "t.abc", "deck": "<presentation id>",
     "clear_end": 5924,
     "figures": {"01": {"file": "topic-01-flow.png",
                        "drive": "<file id>", "slide": "fig_01"}},
     "blocks": [["h1", "Title"], ["p", "Text with `code` and [a](url)"],
                ["bullets", ["one", "two"]], ["numbers", ["one"]],
                ["code", "verbatim"], ["code", "x = 1", "python"],
                ["fig", "01", "Caption title"],
                ["md", "## Markdown subset with ![t](IMAGE:file.png)"]]}

``clear_end`` is the tab's current end index; when given, the text batch
first clears the tab.  ``append_at``, the tab's current end index
instead, adds the blocks after the existing text.  A third element in
a ``code`` block names a Pygments lexer and colors the tokens; without
Pygments the block stays plain.  The text batch writes ``[[IMG:NN]]``
markers; the image batch replaces them bottom-up and links each image
to its Drive file, so send the text batch first, read the tab again,
and confirm the markers sit at the printed indices.  Image URIs are
``URL:NN`` placeholders unless ``--urls`` maps each key to a fetchable
URL, such as a Slides thumbnail ``contentUrl``.

Usage: doccompose.py SPEC.json -o OUT [--urls URLS.json] [--rev REV]
writes OUT.text.json and OUT.img.json (request lists for update_doc).
With ``--rev``, OUT.text.json is a body guarded by that revision ID.
"""
import argparse
import json
import re

DRIVE = "https://drive.google.com/file/d/%s/view"
GRAY = {"red": 0.373, "green": 0.388, "blue": 0.408}
SHADE = {"red": 0.953, "green": 0.957, "blue": 0.961}
INLINE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`")
IMAGE = re.compile(r"!\[([^\]]*)\]\(IMAGE:([^)]+)\)$")
LIST = re.compile(r"(- |\d+\. )")
FENCE = re.compile(r"```(\S*)$")
RESET = "bold,italic,link,weightedFontFamily,fontSize,foregroundColor"
PALETTE = (("Comment", "6e7781"), ("Keyword", "cf222e"),
           ("Name.Function", "8250df"), ("Name.Class", "8250df"),
           ("Name.Decorator", "8250df"), ("Name.Builtin", "953800"),
           ("Name.Tag", "116329"), ("Name.Attribute", "0550ae"),
           ("Literal.String", "0a3069"), ("Literal.Number", "0550ae"),
           ("Generic.Heading", "0550ae"),
           ("Generic.Subheading", "0550ae"),
           ("Generic.Inserted", "116329"),
           ("Generic.Deleted", "82071e"))
# 6.5 inches wide at 16:9 fills a Letter page between default margins.
WIDTH, HEIGHT = 468, 263.25


def highlight(code, lang):
    """Return (start, end, rgb) runs that color the tokens of code."""
    try:
        from pygments.lexers import get_lexer_by_name
        from pygments.util import ClassNotFound
        from pygments.token import string_to_tokentype
    except ImportError:
        return []
    try:
        lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return []
    rules = [(string_to_tokentype(name),
              {k: round(int(c[i:i + 2], 16) / 255, 3)
               for k, i in (("red", 0), ("green", 2), ("blue", 4))})
             for name, c in PALETTE]
    runs, pos = [], 0
    tokens = list(lexer.get_tokens(code))
    if "".join(v for _, v in tokens) != code:
        return []
    for ttype, val in tokens:
        rgb = next((c for t, c in rules if ttype in t), None)
        if rgb and val.strip():
            # Merge with the previous run across whitespace to keep the
            # batch small.
            if runs and runs[-1][2] == rgb and \
                    not code[runs[-1][1]:pos].strip():
                runs[-1] = (runs[-1][0], pos + len(val), rgb)
            else:
                runs.append((pos, pos + len(val), rgb))
        pos += len(val)
    return runs


def md_blocks(md, byfile):
    """Expand the Markdown subset used in issue and PR drafts."""
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        m = IMAGE.match(ln)
        f = FENCE.match(ln)
        if not ln.strip():
            pass
        elif f:
            body, i = [], i + 1
            while i < len(lines) and lines[i] != "```":
                body.append(lines[i])
                i += 1
            out.append(["code", "\n".join(body)] +
                       ([f.group(1)] if f.group(1) else []))
        elif ln.startswith("### "):
            out.append(["h4", ln[4:]])
        elif ln.startswith("## "):
            out.append(["h3", ln[3:]])
        elif m:
            out.append(["fig", byfile[m.group(2)], m.group(1)])
        elif LIST.match(ln):
            bullet = ln.startswith("- ")
            items = []
            while i < len(lines) and LIST.match(lines[i]) and \
                    lines[i].startswith("- ") == bullet:
                items.append(LIST.sub("", lines[i], count=1))
                i += 1
            out.append(["bullets" if bullet else "numbers", items])
            continue
        else:
            out.append(["p", ln])
        i += 1
    return out


class Tab:
    """Lay out text and styles for one tab; indices are tab-relative."""

    def __init__(self, tab, deck="", figures=None, at=None):
        self.tab, self.deck, self.at = tab, deck, at
        self.base = at or 1
        self.figures = figures or {}
        self.byfile = {v["file"]: k for k, v in self.figures.items()}
        self.text, self.ops, self.lists, self.figs = "", [], [], []

    def _rng(self, s, e):
        return {"startIndex": self.base + s, "endIndex": self.base + e,
                "tabId": self.tab}

    def _style(self, s, e, style, fields):
        self.ops.append({"updateTextStyle": {
            "range": self._rng(s, e), "textStyle": style,
            "fields": fields}})

    def _inline(self, raw):
        start, pos = len(self.text), 0
        for m in INLINE.finditer(raw):
            self.text += raw[pos:m.start()]
            s = len(self.text)
            if m.group(1):
                if not m.group(2).startswith(("https://", "http://")):
                    raise ValueError("not an http(s) link: %r" % m.group(2))
                self.text += m.group(1)
                self._style(s, len(self.text),
                            {"link": {"url": m.group(2)}}, "link")
            else:
                self.text += m.group(3)
                self._style(s, len(self.text), {"weightedFontFamily": {
                    "fontFamily": "Roboto Mono"}}, "weightedFontFamily")
            pos = m.end()
        self.text += raw[pos:]
        return start, len(self.text)

    def _para(self, raw, named=None):
        s, e = self._inline(raw)
        self.text += "\n"
        if named:
            self.ops.append({"updateParagraphStyle": {
                "range": self._rng(s, e + 1),
                "paragraphStyle": {"namedStyleType": named},
                "fields": "namedStyleType"}})
        return s, e

    def add(self, block):
        kind = block[0]
        if kind == "md":
            for b in md_blocks(block[1], self.byfile):
                self.add(b)
        elif kind in ("h1", "h2", "h3", "h4"):
            self._para(block[1], "HEADING_" + kind[1])
        elif kind == "p":
            self._para(block[1])
        elif kind in ("bullets", "numbers"):
            s = len(self.text)
            for item in block[1]:
                self._para(item)
            self.lists.append({"createParagraphBullets": {
                "range": self._rng(s, len(self.text) - 1),
                "bulletPreset": ("BULLET_DISC_CIRCLE_SQUARE"
                                 if kind == "bullets"
                                 else "NUMBERED_DECIMAL_ALPHA_ROMAN")}})
        elif kind == "code":
            s = len(self.text)
            self.text += block[1].rstrip("\n") + "\n"
            e = len(self.text)
            self._style(s, e - 1, {
                "weightedFontFamily": {"fontFamily": "Roboto Mono"},
                "fontSize": {"magnitude": 9, "unit": "PT"}},
                "weightedFontFamily,fontSize")
            if len(block) > 2:
                for a, b, rgb in highlight(block[1].rstrip("\n"),
                                           block[2]):
                    self._style(s + a, s + b, {"foregroundColor": {
                        "color": {"rgbColor": rgb}}}, "foregroundColor")
            self.ops.append({"updateParagraphStyle": {
                "range": self._rng(s, e), "paragraphStyle": {
                    "shading": {"backgroundColor": {"color": {
                        "rgbColor": SHADE}}},
                    "lineSpacing": 100,
                    "spaceAbove": {"magnitude": 0, "unit": "PT"},
                    "spaceBelow": {"magnitude": 0, "unit": "PT"}},
                "fields": "shading,lineSpacing,spaceAbove,spaceBelow"}})
        elif kind == "fig":
            self._fig(block[1], block[2])
        else:
            raise ValueError("unknown block: %r" % kind)

    def _fig(self, key, title):
        fig = self.figures[key]
        mark = "[[IMG:%s]]" % key
        s = len(self.text)
        self.text += mark + "\n"
        self.figs.append((self.base + s, mark, key))
        cap = (("Figure %d. %s. `%s` | [snapshot file](" + DRIVE + ")"
                " | [slide](https://docs.google.com/presentation/d/%s/edit"
                "#slide=id.%s)")
               % (len(self.figs), title, fig["file"], fig["drive"],
                  self.deck, fig["slide"]))
        cs, ce = self._para(cap)
        self._style(cs, ce, {"fontSize": {"magnitude": 9, "unit": "PT"},
                             "foregroundColor": {"color": {
                                 "rgbColor": GRAY}}},
                    "fontSize,foregroundColor")
        self.ops.append({"updateParagraphStyle": {
            "range": self._rng(s, ce + 1),
            "paragraphStyle": {"alignment": "CENTER"},
            "fields": "alignment"}})

    def batches(self, clear_end=None, urls=None):
        if any(ord(c) > 127 for c in self.text):
            raise ValueError("non-ASCII text")
        pre = []
        if clear_end:
            rng = {"startIndex": 1, "endIndex": 2, "tabId": self.tab}
            pre = [{"deleteContentRange": {"range": {
                       "startIndex": 1, "endIndex": clear_end - 1,
                       "tabId": self.tab}}},
                   {"deleteParagraphBullets": {"range": rng}},
                   {"updateParagraphStyle": {"range": rng,
                    "paragraphStyle": {"namedStyleType": "NORMAL_TEXT",
                                       "alignment": "START"},
                    "fields": "namedStyleType,alignment"}}]
        body = self.text.rstrip("\n")
        if self.at:
            # The new text splits the last paragraph, so reset the style
            # it would otherwise inherit from that paragraph.
            rng = self._rng(0, len(body))
            text = [{"insertText": {"location": {
                "index": self.at - 1, "tabId": self.tab},
                "text": "\n" + body}},
                {"deleteParagraphBullets": {"range": rng}},
                {"updateParagraphStyle": {"range": rng,
                 "paragraphStyle": {"namedStyleType": "NORMAL_TEXT",
                                    "alignment": "START"},
                 "fields": "namedStyleType,alignment"}},
                {"updateTextStyle": {"range": rng, "textStyle": {},
                 "fields": RESET}}]
        else:
            text = [{"insertText": {"location": {
                "index": 1, "tabId": self.tab}, "text": body}}]
        # Links go after the gray caption style so they keep link color.
        links = [o for o in self.ops if "updateTextStyle" in o
                 and "link" in o["updateTextStyle"]["textStyle"]]
        rest = [o for o in self.ops if o not in links]
        imgs = []
        for idx, mark, key in sorted(self.figs, reverse=True):
            imgs.append({"deleteContentRange": {"range": {
                "startIndex": idx, "endIndex": idx + len(mark),
                "tabId": self.tab}}})
            imgs.append({"insertInlineImage": {
                "uri": (urls or {}).get(key, "URL:" + key),
                "location": {"index": idx, "tabId": self.tab},
                "objectSize": {"width": {"magnitude": WIDTH, "unit": "PT"},
                               "height": {"magnitude": HEIGHT,
                                          "unit": "PT"}}}})
            imgs.append({"updateTextStyle": {
                "range": {"startIndex": idx, "endIndex": idx + 1,
                          "tabId": self.tab},
                "textStyle": {"link": {
                    "url": DRIVE % self.figures[key]["drive"]}},
                "fields": "link"}})
        return pre + text + rest + links + self.lists, imgs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("spec")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--urls", help="JSON map of figure key to image URL")
    p.add_argument("--rev", help="revision ID to guard the text batch")
    args = p.parse_args(argv)
    with open(args.spec) as f:
        spec = json.load(f)
    urls = None
    if args.urls:
        with open(args.urls) as f:
            urls = json.load(f)
    t = Tab(spec["tab"], spec.get("deck", ""), spec.get("figures"),
            spec.get("append_at"))
    for b in spec["blocks"]:
        t.add(b)
    reqs, imgs = t.batches(spec.get("clear_end"), urls)
    text = reqs
    if args.rev:
        text = {"requests": reqs,
                "writeControl": {"requiredRevisionId": args.rev}}
    for suffix, body in (("text", text), ("img", imgs)):
        with open("%s.%s.json" % (args.output, suffix), "w") as f:
            json.dump(body, f, separators=(",", ":"))
    print("%d chars, %d text requests, %d images" % (
        len(t.text), len(reqs), len(t.figs)))
    for idx, mark, _ in sorted(t.figs):
        print("  %s at %d" % (mark, idx))


if __name__ == "__main__":
    main()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
