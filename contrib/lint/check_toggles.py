#!/usr/bin/env python3
# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""
Settings hygiene checker for solvcon.

The settings registry keeps every setting declared once. This checker reads
the sources (C++ under cpp/, Python under solvcon/) without building them and
enforces:

- A declaration (a C++ ToggleSpec or a Python Setting) names its key, doc and
  owner.
- A release or experiment key carries an expiry date, and no declaration is
  past its expiry date.
- No retired key is past its removal date.
- A key literal read, written, bound or watched in the sources matches a
  declaration or a family.

Keys built at runtime are out of reach of a source scan; the read-coverage
report at the end of the test run covers them. Tests are out of scope,
because they declare keys of their own.
"""

import argparse
import ast
import datetime
import pathlib
import re
import sys

KEY = r'[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*'

# A C++ declaration is a ToggleSpec braced initializer.
DECL_OPEN = re.compile(r'\bToggleSpec\s*\{')
FAMILY = re.compile(r'declare_family\s*\(\s*["\'](' + KEY + r')\.\*["\']')
RETIRE = re.compile(r'\bretire\s*\(\s*"(' + KEY + r')"\s*,\s*"(' + KEY
                    + r')"\s*,\s*"(\d{4}-\d{2}-\d{2})"')
# Calls that take a key as their first argument, in either language.
USE = re.compile(
    r'(?:\bget_as\s*<[^>]*>|\bhandle\s*<[^>]*>|\bchoice_index|\bexplain'
    r'|\bon_change|\bset_text|\bunset|\bregistry\(\)\s*\[|\breg\s*\['
    r'|\breg\.set)\s*\(?\s*["\'](' + KEY + r')["\']')

CLOSE = {'{': '}', '(': ')'}


def block_after(text, start):
    """Return the text from ``start``, an opening bracket, to its match,
    skipping C++ strings and comments."""
    opener = text[start]
    depth = 0
    in_string = None
    pos = start
    while pos < len(text):
        ch = text[pos]
        if in_string:
            if ch == '\\':
                pos += 1
            elif ch == in_string:
                in_string = None
        elif text.startswith('//', pos):
            end = text.find('\n', pos)
            pos = len(text) if end < 0 else end
        elif text.startswith('/*', pos):
            end = text.find('*/', pos + 2)
            pos = len(text) if end < 0 else end + 1
        elif ch in '"\'':
            in_string = ch
        elif ch == opener:
            depth += 1
        elif ch == CLOSE[opener]:
            depth -= 1
            if depth == 0:
                return text[start:pos + 1]
        pos += 1
    return text[start:]


def field(block, name):
    """Return the C++ designated initializer ``.name = "value"``."""
    m = re.search(r'\.' + name + r'\s*=\s*"((?:[^"\\]|\\.)*)"', block)
    return m.group(1) if m else None


def python_declarations(text):
    """Yield ``(line, fields)`` for each ``Setting(...)`` call, with the
    string-literal fields it passes: key, doc, owner, category, expires."""
    names = ('key', 'type', 'default', 'doc', 'owner', 'category')
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, 'id', None) or getattr(func, 'attr', None)
        if name != 'Setting':
            continue
        fields = {}
        for pos, arg in enumerate(node.args[:len(names)]):
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                fields[names[pos]] = arg.value
        for kw in node.keywords:
            if isinstance(kw.value, ast.Constant) \
                    and isinstance(kw.value.value, str):
                fields[kw.arg] = kw.value.value
        yield node.lineno, fields


def sources(root):
    for path in sorted((root / 'cpp').rglob('*.[ch]pp')):
        yield path
    for path in sorted((root / 'solvcon').rglob('*.py')):
        yield path


def scan(root, today):
    declared = {}
    families = set()
    uses = []
    problems = []
    for path in sources(root):
        text = path.read_text(encoding='utf-8')
        rel = path.relative_to(root)
        decls = []
        for m in DECL_OPEN.finditer(text):
            block = block_after(text, m.end() - 1)
            m2 = re.search(r'ToggleCategory::(\w+)', block)
            decls.append((text.count('\n', 0, m.start()) + 1, {
                'key': field(block, 'key'), 'doc': field(block, 'doc'),
                'owner': field(block, 'owner'),
                'category': m2.group(1).lower() if m2 else 'ops',
                'expires': field(block, 'expires')}))
        if path.suffix == '.py':
            decls.extend(python_declarations(text))
        for line, fields in decls:
            where = f'{rel}:{line}'
            key = fields.get('key')
            if not key:
                # A family template or a generic helper has no fixed key.
                continue
            if not re.fullmatch(KEY, key):
                problems.append(f'{where}: key "{key}" breaks the grammar')
                continue
            if not fields.get('doc') or not fields.get('owner'):
                problems.append(f'{where}: "{key}" needs a doc and an owner')
            cat = fields.get('category', 'ops')
            expires = fields.get('expires')
            if cat in ('release', 'experiment') and not expires:
                problems.append(
                    f'{where}: the {cat} key "{key}" needs an expiry date')
            elif expires and expires < today:
                problems.append(
                    f'{where}: "{key}" expired on {expires}; remove it')
            if key in declared and declared[key] != where:
                problems.append(
                    f'{where}: "{key}" is also declared at {declared[key]}')
            declared.setdefault(key, where)
        for m in FAMILY.finditer(text):
            families.add(m.group(1) + '.')
        for m in RETIRE.finditer(text):
            if m.group(3) < today:
                line = text.count('\n', 0, m.start()) + 1
                problems.append(
                    f'{rel}:{line}: the retired key "{m.group(1)}" was due '
                    f'for removal on {m.group(3)}')
        for m in USE.finditer(text):
            line = text.count('\n', 0, m.start()) + 1
            uses.append((m.group(1), f'{rel}:{line}'))
    for key, where in uses:
        if key in declared or key.endswith('.'):
            continue
        if any(key.startswith(prefix) for prefix in families):
            continue
        problems.append(f'{where}: "{key}" matches no declaration')
    return declared, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', default=str(
        pathlib.Path(__file__).resolve().parents[2]))
    parser.add_argument('--today', default=datetime.date.today().isoformat(),
                        help='the date to check expiry against (YYYY-MM-DD)')
    parser.add_argument('--list', action='store_true',
                        help='print the declared keys')
    args = parser.parse_args(argv)
    declared, problems = scan(pathlib.Path(args.root), args.today)
    if args.list:
        for key, where in sorted(declared.items()):
            print(f'{key}  {where}')
    for problem in problems:
        print(problem)
    if problems:
        print(f'checktoggles: {len(problems)} problem(s)')
        return 1
    print(f'checktoggles: {len(declared)} declaration(s) clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
