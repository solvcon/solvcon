# Schematics, charts, and screenshots in the note doc

## Where each figure comes from

- **Schematic**: drawn as one slide in the session deck. Use the slide ID
  `<session>_NN` so it can be re-rendered and linked.
- **Chart**: plotted locally (matplotlib) to a PNG.
- **Screenshot**: grabbed from the running app, one window at a time.
  Prefer a Qt widget grab, which renders only the widget. A native window
  works too: find its ID (`xdotool search --name <title>`) and grab just
  that window (`import -window <id>`). Grab the root window only under
  Xvfb. On the user's own desktop, never grab the root window or the whole
  screen, and look at each image before uploading it: crop away anything
  that is not the app, such as a notification or a window on top of it.
  A browser screenshot covers the Chrome tab only; upload it only when the
  tab shows nothing but the doc, the deck, or the app.

Figures under `doc/` are a different thing: they stay PSTricks `.tex`
sources rendered by pstake, as `CLAUDE.md` requires. Never route a note
figure into the repository.

## Per figure

1. **Draw**: build the slide with one guarded `presentations.batchUpdate`
   from `scripts/slidegen.py`. Shape text defaults to centered and gray,
   so the script sets alignment and color. Keep each body under about 40 KB
   by sending one slide per call.
2. **Look**: render `getThumbnail` at `WIDTH2000_PX`, the largest size, not
   the smaller default, and view it. Fix overflow and overlap, then redo.
3. **Keep**: download that 2000-px PNG and upload it to the folder as
   `<session>-NN-<slug>.png`.
4. **Cite**: insert the image into the tab and link the image itself to
   the Drive file. Follow it with a caption paragraph:
   `Figure N. <title>. <file> | snapshot file | slide`, with the last two
   linked to the Drive file and to `<deck>/edit#slide=id.<slide-id>`.
5. **Verify**: read the tab back. Count the images and links, and check that
   no `[[IMG:NN]]` marker is left.

## Inserting the image without sharing

- **Slides**: the `WIDTH2000_PX` thumbnail URL is fetchable for about 30
  minutes without credentials. `insertInlineImage` takes it directly.
- **Local PNG** (chart, screenshot): stage the PNGs in an HTML file as
  `data:` URIs, upload it to the folder with conversion to a Google Doc, and
  read the staging doc. Each `inlineObjects[...].imageProperties.contentUri`
  works for about 30 minutes. Leave the staging doc in the folder.
- **Browser** (last resort, when connected): drag the PNG onto the Docs
  caret. It is slow and needs focus clicks, so use it only when neither
  route above works.
- Docs copies the image on insert, so the figure stays after the URL
  expires.

## Refresh

Drive cannot replace a file's content through the connector. To refresh a
figure, re-render it by slide ID and upload a new PNG under the same name.
Rename the old file with a `-vN` suffix and keep it. Update the image link
and the caption links of every tab that shows the figure.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
