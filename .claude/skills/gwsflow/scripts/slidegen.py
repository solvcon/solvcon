#!/usr/bin/env python3
"""Build a Google Slides batchUpdate body for one schematic slide.

The spec is JSON on an inch grid (a 16:9 slide is 10 by 5.625 inches)::

    {"slide": "fig_01", "index": 1,
     "title": "...", "subtitle": "...",
     "elements": [
       {"box": [x, y, w, h], "text": "...", "kind": "docs", "size": 13},
       {"text_box": [x, y, w, h], "text": "...", "size": 11},
       {"line": [x1, y1, x2, y2], "dash": "DASH"}]}

Box keys: ``kind`` (a color name in KINDS or "none"), ``size``, ``bold``,
``bold_first`` (bold the first line), ``align``, ``valign``, ``shape``,
``dash``, ``weight``, and ``color``.  Line keys: ``end``, ``start``,
``dash``, ``color``, and ``weight``.

Usage: slidegen.py SPEC.json --rev REVISION_ID [-o OUT.json]
"""
import argparse
import json
import sys

EMU = 914400
FONT = "Roboto"
INK = "#202124"
MUTED = "#5F6368"
# Fill and outline colors per kind.
KINDS = {
    "gray": ("#F1F3F4", "#9AA0A6"), "white": ("#FFFFFF", "#9AA0A6"),
    "slides": ("#FEF7E0", "#F9AB00"), "amber": ("#FDE293", "#F9AB00"),
    "drive": ("#E6F4EA", "#34A853"), "green": ("#CEEAD6", "#34A853"),
    "docs": ("#E8F0FE", "#4285F4"), "red": ("#FCE8E6", "#EA4335"),
}


def rgb(hexcolor):
    h = hexcolor.lstrip("#")
    return {k: round(int(h[i:i + 2], 16) / 255, 3)
            for k, i in (("red", 0), ("green", 2), ("blue", 4))}


class Slide:
    """Accumulate the requests that draw one slide."""

    def __init__(self, sid, index=None):
        self.sid, self.req, self.n = sid, [], 0
        create = {"objectId": sid,
                  "slideLayoutReference": {"predefinedLayout": "BLANK"}}
        if index is not None:
            create["insertionIndex"] = index
        self.req.append({"createSlide": create})

    def _id(self, tag):
        self.n += 1
        return "%s_%s%d" % (self.sid, tag, self.n)

    def _props(self, x, y, w, h):
        def emu(v):
            return {"magnitude": max(int(v * EMU), 1), "unit": "EMU"}
        return {"pageObjectId": self.sid,
                "size": {"width": emu(w), "height": emu(h)},
                "transform": {"scaleX": 1, "scaleY": 1,
                              "translateX": int(x * EMU),
                              "translateY": int(y * EMU), "unit": "EMU"}}

    def box(self, x, y, w, h, text="", kind="gray", size=14, bold=False,
            bold_first=False, align="CENTER", valign="MIDDLE",
            shape="ROUND_RECTANGLE", dash="SOLID", weight=1.25, color=INK):
        oid = self._id("b")
        self.req.append({"createShape": {
            "objectId": oid, "shapeType": shape,
            "elementProperties": self._props(x, y, w, h)}})
        props, fields = {}, []
        if valign != ("TOP" if shape == "TEXT_BOX" else "MIDDLE"):
            props["contentAlignment"] = valign
            fields.append("contentAlignment")
        if kind != "none":
            fill, edge = KINDS[kind]
            props["shapeBackgroundFill"] = {
                "solidFill": {"color": {"rgbColor": rgb(fill)}}}
            props["outline"] = {
                "outlineFill": {"solidFill": {
                    "color": {"rgbColor": rgb(edge)}}},
                "weight": {"magnitude": weight, "unit": "PT"}}
            fields += ["shapeBackgroundFill.solidFill.color",
                       "outline.outlineFill.solidFill.color",
                       "outline.weight"]
            if dash != "SOLID":
                props["outline"]["dashStyle"] = dash
                fields.append("outline.dashStyle")
        elif shape != "TEXT_BOX":
            props["shapeBackgroundFill"] = {"propertyState": "NOT_RENDERED"}
            props["outline"] = {"propertyState": "NOT_RENDERED"}
            fields += ["shapeBackgroundFill.propertyState",
                       "outline.propertyState"]
        # A text box already has no fill or outline.
        if fields:
            self.req.append({"updateShapeProperties": {
                "objectId": oid, "shapeProperties": props,
                "fields": ",".join(fields)}})
        if text:
            self._text(oid, text, size, bold, bold_first, align, color)
        return oid

    def text_box(self, x, y, w, h, text, size=14, bold=False,
                 bold_first=False, align="START", valign="TOP", color=INK):
        return self.box(x, y, w, h, text, kind="none", size=size, bold=bold,
                        bold_first=bold_first, align=align, valign=valign,
                        shape="TEXT_BOX", color=color)

    def _text(self, oid, text, size, bold, bold_first, align, color):
        self.req.append({"insertText": {"objectId": oid, "text": text}})
        style = {"fontFamily": FONT,
                 "fontSize": {"magnitude": size, "unit": "PT"}}
        fields = ["fontFamily", "fontSize"]
        if bold:
            style["bold"] = True
            fields.append("bold")
        if color != INK:
            style["foregroundColor"] = {"opaqueColor": {"rgbColor":
                                                        rgb(color)}}
            fields.append("foregroundColor")
        self.req.append({"updateTextStyle": {
            "objectId": oid, "textRange": {"type": "ALL"},
            "style": style, "fields": ",".join(fields)}})
        if bold_first and "\n" in text:
            self.req.append({"updateTextStyle": {
                "objectId": oid,
                "textRange": {"type": "FIXED_RANGE", "startIndex": 0,
                              "endIndex": text.index("\n")},
                "style": {"bold": True}, "fields": "bold"}})
        # Slides centers shape text but starts text-box text by default.
        if align != "START":
            self.req.append({"updateParagraphStyle": {
                "objectId": oid, "textRange": {"type": "ALL"},
                "style": {"alignment": align}, "fields": "alignment"}})

    def line(self, x1, y1, x2, y2, end="FILL_ARROW", start="NONE",
             dash="SOLID", color=MUTED, weight=1.75):
        """Draw a straight line; x2 >= x1 and y2 >= y1."""
        if x2 < x1 or y2 < y1:
            raise ValueError("draw the line left to right, top to bottom "
                             "and swap the arrow ends instead")
        oid = self._id("l")
        self.req.append({"createLine": {
            "objectId": oid, "category": "STRAIGHT",
            "elementProperties": self._props(x1, y1, x2 - x1, y2 - y1)}})
        self.req.append({"updateLineProperties": {
            "objectId": oid, "lineProperties": {
                "lineFill": {"solidFill": {"color": {"rgbColor":
                                                     rgb(color)}}},
                "weight": {"magnitude": weight, "unit": "PT"},
                "dashStyle": dash, "endArrow": end, "startArrow": start},
            "fields": ("lineFill.solidFill.color,weight,dashStyle,"
                       "endArrow,startArrow")}})
        return oid

    def title(self, text, sub=None):
        self.text_box(0.35, 0.2, 9.3, 0.55, text, size=24, bold=True)
        if sub:
            self.text_box(0.35, 0.72, 9.3, 0.4, sub, size=14, color=MUTED)


def build(spec):
    s = Slide(spec["slide"], spec.get("index"))
    if "title" in spec:
        s.title(spec["title"], spec.get("subtitle"))
    for el in spec.get("elements", []):
        el = dict(el)
        if "box" in el:
            s.box(*el.pop("box"), **el)
        elif "text_box" in el:
            s.text_box(*el.pop("text_box"), **el)
        elif "line" in el:
            s.line(*el.pop("line"), **el)
        else:
            raise ValueError("unknown element: %r" % el)
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("spec")
    p.add_argument("--rev", required=True,
                   help="revisionId from a read taken after the last write")
    p.add_argument("-o", "--output")
    args = p.parse_args(argv)
    with open(args.spec) as f:
        s = build(json.load(f))
    body = json.dumps({"requests": s.req,
                       "writeControl": {"requiredRevisionId": args.rev}},
                      separators=(",", ":"))
    if args.output:
        with open(args.output, "w") as f:
            f.write(body)
    else:
        sys.stdout.write(body + "\n")
    sys.stderr.write("%d requests, %d bytes\n" % (len(s.req), len(body)))


if __name__ == "__main__":
    main()

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
