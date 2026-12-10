# Issue and PR drafts in the note doc

## Tabs

- The issue draft gets a tab, `<agent> MMDD <topic> issue draft`. Each PR draft
  gets a sub tab under it, `<agent> MMDD <topic> PR N draft`.
- When the user picks one PR and no issue, use a single PR tab and drop the
  sub tabs.

## Layout of each draft tab

1. A header: the target repository, the status ("draft, not filed"), the
   title, and for a PR its branch, base, and diff line count.
2. **Markdown source**, in a fixed-width (Roboto Mono) block. This is the
   exact text to paste into GitHub. Each figure is an image placeholder:
   `![<title>](IMAGE:<file>)`, naming the PNG in the upload folder.
3. **Rendered**: the same Markdown rendered as Docs text, with each
   placeholder replaced by the image itself and its caption.
4. **Code review guide**, in a PR tab only, after the rendered text. It is
   for the reviewer and is not pasted into GitHub. Give the reading order,
   what to check in each file and why, the risky spots, and the commands
   that verify the change. Quote the key hunks of the branch as
   syntax-highlighted snippets, each labeled with its path and line range.

The source always comes before the rendered text. `scripts/doccompose.py`
builds both from one Markdown string: a `code` block for the source and an
`md` block for the rendered text. For the code review guide, a
`code` block with a language name (`["code", text, "python"]`) colors
the tokens, and `append_at` adds the guide to the end of an existing tab.

## Prose

- Follow `create-pr` for the subject, the body, and the sentence style.
- Write one line per paragraph in the source. GitHub prose is never
  hard-wrapped.
- A PR cites its issue as "Related to Issue #N", never with a closing
  keyword. Name each number as an issue or a PR: "Related to Issue #1234 and
  PR #5677".
  Write `#ISSUE` until the issue exists.
- No AI attribution, no `Co-Authored-By`, and no session URL.
- Describe only what the branch contains, and give the real test results.
- Keep the Markdown source free of Drive, Docs, and Slides links and IDs.
  Figures go in only as `IMAGE:` placeholders.

## Line counts

Take the counts from `git diff --shortstat <base>...<branch>` and quote them
in the header and in the staged plan. Refresh them after every rebase.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
