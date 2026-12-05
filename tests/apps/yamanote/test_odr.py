# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from solvcon.apps.yamanote import odr


CURVE = Path(__file__).parent / 'data' / 'odr_curve.xodr'


def test_read_curve_file():
    roadmap = odr.load(CURVE)
    assert isinstance(roadmap, odr.RoadMap)
    assert roadmap.sources[0].layer is None
    header = roadmap.header
    assert (header.rev_major, header.rev_minor, header.name) == (1, 8, 'curve')
    assert header.geo_reference is None
    assert header.offset is None
    assert list(roadmap.roads) == [0]
    road = roadmap.roads[0]
    assert (road.id, road.name, road.length) == (0, 'Bend', 130.0)
    assert road.rule == 'LHT'
    section, = road.sections
    assert section.s0 == 0.0
    assert section.lanes == {
        1: 'driving', 0: 'none', -1: 'driving', -2: 'biking'}
    assert road.geometries == [
        odr.Line(0, 30, 10, 20, 0.5),
        odr.Spiral(30, 40, 36.32704, 34.38276, 0.5, 0, 0.02),
        odr.Arc(70, 40, 68, 60, 0.9, 0.02),
        odr.ParamPoly3(110, 20, 90, 90, 1.7, 0, 20, 0, 0,
                       0, 0, 1, 0, 'normalized')]


def test_append_same_file_allocates_new_serials():
    roadmap = odr.load(CURVE, layer='railway')
    first = roadmap.roads[0]
    roadmap.label = 'Yamanote'
    assert odr.load(CURVE, roadmap, layer='railway',
                    assume_aligned=True) is roadmap
    assert roadmap.roads[0] is first
    assert roadmap.label == 'Yamanote'
    assert [s.header.name for s in roadmap.sources] == ['curve', 'curve']
    assert [s.road_ids for s in roadmap.sources] == [(0,), (1,)]
    assert [s.layer for s in roadmap.sources] == ['railway', 'railway']
    for collection in (roadmap.roads, roadmap.lanes, roadmap.boundaries):
        assert sorted(collection) == list(range(len(collection)))
        assert all(item.serial_id == key for key, item in collection.items())
    for road in roadmap.roads.values():
        lane = road.sections[0].lane_records[-2]
        assert roadmap.lanes[lane.serial_id] is lane


def test_append_maps_without_geo_reference_requires_confirmation():
    roadmap = odr.load(CURVE)
    with pytest.raises(ValueError, match='assume_aligned=True'):
        odr.load(CURVE, roadmap)
    assert roadmap == odr.load(CURVE)


def test_append_maps_with_declared_projections():
    def referenced(path, crs):
        root = ET.parse(path).getroot()
        ET.SubElement(root.find('header'), 'geoReference').text = crs
        return BytesIO(ET.tostring(root))

    roadmap = odr.load(referenced(CURVE, 'EPSG:6677'))
    with pytest.raises(ValueError, match='different frames'):
        odr.load(referenced(CURVE, 'EPSG:32654'), roadmap,
                 assume_aligned=True)
    assert len(roadmap.sources) == 1
    assert odr.load(referenced(CURVE, 'EPSG:6677'), roadmap) is roadmap
    assert roadmap.roads[1].geometries[0].x0 == 10
    assert roadmap.roads[0].geometries[0].x0 == 10


@pytest.mark.parametrize('tag', ['geoReference', 'offset'])
def test_append_requires_matching_frame(tag):
    roadmap = odr.load(CURVE)
    root = ET.parse(CURVE).getroot()
    elem = ET.SubElement(root.find('header'), tag)
    if tag == 'geoReference':
        elem.text = '+proj=tmerc'
    else:
        elem.attrib.update(x='1', y='0', z='0', hdg='0')
    with pytest.raises(ValueError, match='different frames'):
        odr.load(BytesIO(ET.tostring(root)), roadmap, assume_aligned=True)
    assert roadmap == odr.load(CURVE)


def test_frame_and_section_offsets():
    root = ET.parse(CURVE).getroot()
    header = root.find('header')
    ET.SubElement(header, 'geoReference').text = ' +proj=tmerc '
    ET.SubElement(header, 'offset', x='10', y='-20', z='0', hdg='0.2')
    road = root.find('road')
    road.set('id', '007')
    sec = ET.SubElement(road.find('lanes'), 'laneSection', s='110')
    ET.SubElement(ET.SubElement(sec, 'left'), 'lane', id='1', type='rail')
    ET.SubElement(ET.SubElement(sec, 'center'), 'lane', id='0', type='none')
    geometry = road.find('planView/geometry')
    geometry.remove(geometry.find('line'))
    ET.SubElement(geometry, 'poly3', a='1', b='-2', c='3', d='-4')

    roadmap = odr.load(BytesIO(ET.tostring(root)))
    assert roadmap.header.geo_reference == '+proj=tmerc'
    assert roadmap.header.offset == (10, -20, 0, 0.2)
    road = roadmap.roads[0]
    assert [sec.s0 for sec in road.sections] == [0, 110]
    assert road.sections[1].lanes == {1: 'rail', 0: 'none'}
    assert road.geometries[0] == odr.Poly3(
        0, 30, 10, 20, 0.5, 1, -2, 3, -4)


@pytest.mark.parametrize(('old', 'new', 'message'), [
    ('<line/>', '<future/>', 'unknown plan geometry <future>'),
    ('<line/>', '', 'expected one shape'),
    ('<arc curvature="0.02"/>', '<arc/>', "missing attribute 'curvature'"),
    ('revMajor="1"', '', "header: missing attribute 'revMajor'"),
    ('length="130.0"', 'length="long"', 'road \'7\''),
])
def test_unsupported_input(old, new, message):
    data = CURVE.read_bytes().replace(old.encode(), new.encode())
    with pytest.raises(ValueError, match=message):
        odr.load(BytesIO(data))


def test_reject_other_xml_root():
    with pytest.raises(ValueError, match='expected an ODR document'):
        odr.load(BytesIO(b'<osm/>'))


def test_reject_external_include():
    root = ET.parse(CURVE).getroot()
    ET.SubElement(root, 'include', file='part.xodr')
    with pytest.raises(ValueError, match='external ODR includes'):
        odr.load(BytesIO(ET.tostring(root)))


def test_keep_distinct_road_ids():
    root = ET.parse(CURVE).getroot()
    other = ET.parse(CURVE).getroot().find('road')
    other.set('id', '07')
    root.append(other)
    vendor = ET.SubElement(other, 'userData', code='vendor')
    ET.SubElement(vendor, 'include', name='drawing')
    assert list(odr.load(BytesIO(ET.tostring(root))).roads) == [
        0, 1]


def test_blank_geo_reference():
    root = ET.parse(CURVE).getroot()
    ET.SubElement(root.find('header'), 'geoReference').text = ' \n '
    roadmap = odr.load(BytesIO(ET.tostring(root)))
    assert roadmap.header.geo_reference is None


def test_duplicate_road_id():
    root = ET.parse(CURVE).getroot()
    root.append(root.find('road'))
    with pytest.raises(ValueError, match="duplicate road ID '7'"):
        odr.load(BytesIO(ET.tostring(root)))


@pytest.mark.parametrize(('lane_id', 'message'), [
    ('-1', 'duplicate lane ID -1'),
    ('2', 'lane 2 on wrong side right'),
])
def test_reject_invalid_lane_id(lane_id, message):
    root = ET.parse(CURVE).getroot()
    root.find(".//right/lane[@id='-2']").set('id', lane_id)
    with pytest.raises(ValueError, match=message):
        odr.load(BytesIO(ET.tostring(root)))


def test_profiles_and_shared_boundaries():
    road = odr.load(CURVE).roads[0]
    assert road.refline.plan is road.geometries
    assert road.refline.elevation.segs == [(0, 5, 0, 0.001, 0)]
    assert road.refline.superelevation.segs == [
        (30, 0, 0.001, 0, 0), (70, 0.04, 0, 0, 0)]
    sec = road.sections[0]
    assert sec.lane_records[-1].inner is sec.center
    assert sec.lane_records[1].inner is sec.center
    assert sec.lane_records[-2].inner is sec.lane_records[-1].outer
    assert sec.center.marks[0].type == 'broken'
    assert sec.lane_records[-2].border.segs[1] == (30, -4.5, -0.05, 0, 0)
    assert sec.lane_records[1].width.segs == [(0, 3, 0, 0, 0)]


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
