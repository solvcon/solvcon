# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from io import BytesIO, StringIO
import pickle
from xml.etree import ElementTree

import pytest

from solvcon import XmlDocument, XmlElement, XmlParseError


def test_edit_repeated_children_and_write():
    doc = XmlDocument()
    doc.from_xml('<road><laneSection s="0"/><laneSection s="8"/></road>')
    first, second = doc.root.findall('laneSection')
    second.attrib['s'] = '11'
    second.add_child('note').text = 'tram & rail'
    doc.root.attrib['label'] = 'A & B'
    doc.from_xml(doc.to_xml())
    assert [n.get('s') for n in doc.root] == ['0', '11']
    assert doc.root.get('label') == 'A & B'
    assert doc.root.findtext('laneSection/note') == 'tram & rail'
    assert first.get('s') == '0'


def test_unknown_namespaces_and_mixed_content():
    data = ('<r xmlns="urn:a" xmlns:x="urn:b" x:id="1" id="2">'
            'A<x:b/>B<b xmlns="">C</b>D&#13;</r>')
    doc = XmlDocument()
    doc.from_xml(data)
    reread = XmlDocument()
    reread.from_xml(doc.to_xml())
    root = reread.root
    assert (root.tag, root.text) == ('{urn:a}r', 'A')
    assert list(root.itertext()) == ['A', 'B', 'C', 'D\r']
    assert dict(root.attrib) == {'{urn:b}id': '1', 'id': '2'}
    assert [(n.tag, n.text, n.tail) for n in root] == [
        ('{urn:b}b', '', 'B'), ('b', 'C', 'D\r')]


def test_construct_and_write_document():
    root = XmlElement('record')
    root.attrib['xml-label'] = 'station'
    root.add_child('name').text = 'Yamanote'
    doc = XmlDocument(root)
    copy = XmlDocument.load(StringIO(doc.to_xml()))
    assert copy.root.findtext('name') == 'Yamanote'


def test_attribute_views_capture_the_values_before_an_edit():
    root = XmlElement('r', {'first': '1'})
    attrs = root.attrib
    assert 1 not in attrs
    iterator = iter(attrs)
    keys, values, items = attrs.keys(), attrs.values(), attrs.items()
    attrs['first'] = 'updated'
    attrs['second'] = '2'
    assert list(iterator) == list(keys) == ['first']
    assert list(values) == ['1']
    assert list(items) == [('first', '1')]
    assert root.get('first') == 'updated'
    del attrs['second']
    assert dict(attrs) == {'first': 'updated'}


def test_invalid_child_attributes_leave_parent_unchanged():
    root = XmlElement('r')
    with pytest.raises(TypeError):
        root.add_child('child', {'attr': 1})
    assert list(root) == []


def test_write_namespace_and_attribute_whitespace():
    root = XmlElement('{urn:rail&road}station')
    root.attrib['{http://www.w3.org/XML/1998/namespace}lang'] = 'ja'
    root.attrib['label'] = 'a\r\n\t<&"'
    child = root.add_child('local')
    child.tail = '\r'
    result = ElementTree.fromstring(XmlDocument(root).to_xml())
    assert result.tag == root.tag
    assert result.attrib == dict(root.attrib)
    assert (result[0].tag, result[0].tail) == ('local', '\r')


def test_encoding_and_stream_inputs(tmp_path):
    text = '<?xml version="1.0" encoding="iso-8859-1"?><r>caf\xe9</r>'
    data = text.encode('iso-8859-1')
    path = tmp_path / 'map.xml'
    path.write_bytes(data)
    for source in (path, BytesIO(data), StringIO(text)):
        assert XmlDocument.load(source).root.text == 'caf\xe9'
    doc = XmlDocument()
    for source in (data, text):
        doc.from_xml(source)
        assert doc.root.text == 'caf\xe9'


def test_missing_file(tmp_path):
    path = tmp_path / 'missing.xml'
    with pytest.raises(FileNotFoundError) as caught:
        XmlDocument.load(path)
    assert caught.value.filename == path


def test_parse_error_preserves_previous_tree():
    doc = XmlDocument(XmlElement('old'))
    bad = b'<root>\n</wrong>'
    with pytest.raises(XmlParseError) as caught:
        doc.from_xml(bad)
    assert caught.value.position == (2, 2)
    assert isinstance(caught.value, ElementTree.ParseError)
    restored = pickle.loads(pickle.dumps(caught.value))
    assert restored.position == caught.value.position
    assert restored.code == caught.value.code
    assert doc.root.tag == 'old'
    with pytest.raises(XmlParseError) as caught:
        XmlDocument.load(BytesIO(bad))
    assert caught.value.position == (2, 2)


@pytest.mark.parametrize('tag', ['bad name', 'p:unbound', '1st'])
def test_invalid_element_name(tag):
    with pytest.raises(ValueError):
        XmlDocument(XmlElement(tag)).to_xml()


def test_invalid_text_and_empty_document():
    doc = XmlDocument()
    with pytest.raises(RuntimeError, match='no root'):
        doc.to_xml()
    doc.root = XmlElement('r')
    doc.root.tail = 'outside the document\x00'
    assert doc.to_xml() == '<r></r>'
    doc.root.text = 'a\x00b'
    with pytest.raises(ValueError, match='invalid character'):
        doc.to_xml()


def test_deep_tree():
    doc = XmlDocument()
    data = '<x>' * 1050 + 'leaf' + '</x>' * 1050
    doc.from_xml(data)
    assert doc.to_xml() == data

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
