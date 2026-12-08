# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from solvcon.apps.yamanote import odr


CURVE = Path(__file__).parent / 'data' / 'odr_curve.xodr'
JUNCTION = CURVE.with_name('odr_junction.xodr')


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
    assert (road.rule, road.junction, road.successor) == ('LHT', None, None)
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


def test_append_to_road_map():
    roadmap = odr.load(CURVE)
    road = roadmap.roads[0]
    root = ET.parse(JUNCTION).getroot()
    header = root.find('header')
    header.attrib.update(north='2', south='-3', east='5', west='1')
    ET.SubElement(header, 'offset', x='0', y='0', z='0', hdg='0')
    roadmap.header.east = None
    roadmap.header.user_data.append(('source', 'curve'))

    data = BytesIO(ET.tostring(root))
    assert odr.load(data, roadmap, assume_aligned=True) is roadmap
    assert list(roadmap.roads) == [0, 1, 2]
    assert roadmap.roads[0] is road
    header = roadmap.header
    assert header.name == header.date == ''
    assert (header.north, header.south, header.east, header.west) == (
        2, -3, 5, 0)
    assert header.user_data == [('source', 'curve'), ('source', 'example')]
    connection, = roadmap.junctions[0].connections
    assert (connection.incoming_road, connection.connecting_road) == (
        2, 1)
    assert connection.lane_links == [(-2, -1)]
    signal, = roadmap.roads[1].signals
    reference, = roadmap.roads[2].signal_refs
    assert signal.id == reference.signal_id == 0


@pytest.mark.parametrize(('first', 'second'), [
    (CURVE, JUNCTION), (JUNCTION, CURVE),
])
def test_source_headers_follow_load_order(first, second):
    expected = [odr.load(path).header for path in (first, second)]
    roadmap = odr.load(first)
    assert roadmap.source_headers == expected[:1]
    odr.load(second, roadmap, assume_aligned=True)
    assert roadmap.header.name == roadmap.header.date == ''
    roadmap.header.geo_reference = 'edited'
    roadmap.header.user_data.clear()
    assert roadmap.source_headers == expected


def test_select_records_from_multiple_sources_by_layer():
    roadmap = odr.load(CURVE, layer='railway')
    odr.load(JUNCTION, roadmap, layer='street', assume_aligned=True)
    root = ET.parse(CURVE).getroot()
    root.find('road').set('id', '07')
    odr.load(BytesIO(ET.tostring(root)), roadmap, layer='railway',
             assume_aligned=True)

    rails = [src for src in roadmap.sources if src.layer == 'railway']
    assert [rid for src in rails for rid in src.road_ids] == [0, 3]
    assert all(not src.junction_ids for src in rails)
    street, = (src for src in roadmap.sources if src.layer == 'street')
    assert street.road_ids == (1, 2)
    assert street.junction_ids == (0,)
    assert street.header is roadmap.source_headers[1]


def test_append_keeps_map_name_and_date_set_by_caller():
    roadmap = odr.load(CURVE)
    assert roadmap.label == 'curve'
    roadmap.label = 'Combined'
    roadmap.header.date = '2026-12-03'
    odr.load(JUNCTION, roadmap, assume_aligned=True)
    assert roadmap.label == 'Combined'
    assert roadmap.sources[0].header.name == 'curve'
    assert (roadmap.header.name, roadmap.header.date) == (
        'Combined', '2026-12-03')


def test_label_can_match_source_name():
    roadmap = odr.load(CURVE, layer='railway')
    roadmap.label = 'curve'
    odr.load(JUNCTION, roadmap, layer='street', assume_aligned=True)
    assert roadmap.label == 'curve'
    roadmap.label = 'Tokyo'
    roadmap.sources[0].layer = 'metro'
    assert roadmap.label == 'Tokyo'
    assert [s.layer for s in roadmap.sources] == ['metro', 'street']
    assert [h.name for h in roadmap.source_headers] == ['curve', 'Junction']


def test_append_same_file_allocates_new_serials():
    roadmap = odr.load(JUNCTION, layer='street')
    first, second = roadmap.roads.values()
    odr.load(JUNCTION, roadmap, layer='street', assume_aligned=True)
    copy_first, copy_second = (roadmap.roads[i] for i in (2, 3))
    assert copy_first.predecessor.element_id == copy_second.id
    assert copy_first.junction == copy_second.successor.element_id == 1
    conn, = roadmap.junctions[1].connections
    assert (conn.incoming_road, conn.connecting_road) == (3, 2)
    assert copy_second.signal_refs[0].signal_id == copy_first.signals[0].id
    assert copy_first.signals[0].id != first.signals[0].id
    for collection in (roadmap.roads, roadmap.lanes, roadmap.objects,
                       roadmap.signals, roadmap.boundaries, roadmap.junctions):
        assert sorted(collection) == list(range(len(collection)))
        assert all(item.serial_id == key for key, item in collection.items())
    for road in (first, second, copy_first, copy_second):
        for section in road.sections:
            for lane in section.lane_records.values():
                assert roadmap.lanes[lane.id] is lane
        for obj in road.objects + road.structures:
            assert roadmap.objects[obj.serial_id] is obj
    with pytest.raises(KeyError):
        roadmap.roads['01']


@pytest.mark.parametrize(('path', 'attr', 'value', 'message'), [
    ('road', 'id', '02', 'duplicate road'),
    ('road/link/predecessor', 'elementId', 'missing', 'unknown road'),
    ('junction/connection', 'incomingRoad', 'missing', 'unknown road'),
    ('road/signals/signalReference', 'id', 'missing', 'unknown signal'),
    ('junction', 'type', 'crossing', 'crossing junctions'),
    ('junction/connection', 'connectingRoad', None,
     'no connectingRoad or linkedRoad'),
])
def test_failed_append_keeps_existing_map(path, attr, value, message):
    roadmap = odr.load(JUNCTION)
    root = ET.parse(JUNCTION).getroot()
    if value is None:
        del root.find(path).attrib[attr]
    else:
        root.find(path).set(attr, value)
    with pytest.raises(ValueError, match=message):
        odr.load(BytesIO(ET.tostring(root)), roadmap, assume_aligned=True)
    assert roadmap == odr.load(JUNCTION)


@pytest.mark.parametrize('tag', ['object', 'bridge', 'connection'])
def test_serial_assignment_rejects_missing_source_id(tag):
    root = ET.parse(JUNCTION).getroot()
    del root.find('.//' + tag).attrib['id']
    with pytest.raises(ValueError, match=f"{tag}: missing attribute 'id'"):
        odr.load(BytesIO(ET.tostring(root)))


def test_append_maps_without_geo_reference_requires_confirmation():
    roadmap = odr.load(CURVE)
    with pytest.raises(ValueError, match='assume_aligned=True'):
        odr.load(JUNCTION, roadmap)
    assert roadmap == odr.load(CURVE)


def test_append_maps_with_declared_projections():
    def referenced(path, crs):
        root = ET.parse(path).getroot()
        ET.SubElement(root.find('header'), 'geoReference').text = crs
        return BytesIO(ET.tostring(root))

    roadmap = odr.load(referenced(CURVE, 'EPSG:6677'))
    with pytest.raises(ValueError, match='different frames'):
        odr.load(referenced(JUNCTION, 'EPSG:32654'), roadmap,
                 assume_aligned=True)
    assert len(roadmap.sources) == 1
    assert odr.load(referenced(JUNCTION, 'EPSG:6677'), roadmap) is roadmap
    assert roadmap.roads[1].geometries[0].x0 == 0
    assert roadmap.roads[0].geometries[0].x0 == 10


@pytest.mark.parametrize('tag', ['geoReference', 'offset'])
def test_append_requires_matching_frame(tag):
    roadmap = odr.load(CURVE)
    root = ET.parse(JUNCTION).getroot()
    elem = ET.SubElement(root.find('header'), tag)
    if tag == 'geoReference':
        elem.text = '+proj=tmerc'
    else:
        elem.attrib.update(x='1', y='0', z='0', hdg='0')
    with pytest.raises(ValueError, match='different frames'):
        odr.load(BytesIO(ET.tostring(root)), roadmap, assume_aligned=True)
    assert roadmap == odr.load(CURVE)


def test_frame_links_and_section_offsets():
    root = ET.parse(CURVE).getroot()
    header = root.find('header')
    ET.SubElement(header, 'geoReference').text = ' +proj=tmerc '
    ET.SubElement(header, 'offset', x='10', y='-20', z='0', hdg='0.2')
    road = root.find('road')
    road.set('id', '007')
    road.set('junction', 'J1')
    ET.SubElement(root, 'junction', id='J1')
    link = ET.Element('link')
    road.insert(0, link)
    ET.SubElement(link, 'predecessor', elementType='road', elementId='007',
                  contactPoint='end')
    ET.SubElement(link, 'successor', elementType='junction', elementId='J1')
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
    assert road.junction == 0
    assert road.predecessor == odr.RoadLink(
        'road', 0, 'end', None, None)
    assert road.successor == odr.RoadLink(
        'junction', 0, None, None, None)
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


@pytest.mark.parametrize('tag', ['object', 'bridge', 'tunnel'])
def test_duplicate_object_id(tag):
    root = ET.parse(JUNCTION).getroot()
    first, second = root.findall('road')
    ET.SubElement(second, 'objects').append(first.find('objects/' + tag))
    with pytest.raises(ValueError, match=f'duplicate {tag} ID'):
        odr.load(BytesIO(ET.tostring(root)))


def test_duplicate_signal_id_across_roads():
    root = ET.parse(JUNCTION).getroot()
    first, second = root.findall('road')
    second.find('signals').append(first.find('signals/signal'))
    with pytest.raises(ValueError, match="duplicate signal ID 's'"):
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


@pytest.mark.parametrize(('junction_type', 'connection_type', 'incoming'), [
    ('virtual', 'virtual', None),
    ('virtual', 'default', '-1'),
    ('default', 'virtual', '-1'),
])
def test_virtual_junction_is_unsupported(junction_type, connection_type,
                                         incoming):
    root = ET.parse(CURVE).getroot()
    junction = ET.SubElement(root, 'junction', id='J', type=junction_type)
    conn = ET.SubElement(junction, 'connection', id='0', type=connection_type)
    if incoming is not None:
        conn.set('incomingRoad', incoming)
    with pytest.raises(ValueError, match="junction 'J': .*virtual"):
        odr.load(BytesIO(ET.tostring(root)))


def test_crossing_junction_is_unsupported():
    root = ET.parse(JUNCTION).getroot()
    junction = root.find('junction')
    junction.remove(junction.find('connection'))
    junction.set('type', 'crossing')
    for index, road_id in enumerate(('01', '02')):
        ET.SubElement(junction, 'roadSection', id=str(index), roadId=road_id,
                      sStart='0', sEnd='10')
    with pytest.raises(ValueError, match="junction 'J': .*crossing"):
        odr.load(BytesIO(ET.tostring(root)))


def test_junction_and_road_records():
    roadmap = odr.load(JUNCTION)
    road = roadmap.roads[0]
    assert roadmap.header.user_data == [('source', 'example')]
    assert road.user_data == [('osm:stop', 'first'), ('osm:stop', 'second')]
    assert road.lane_offset.segs == [(0, -1.5, 0, 0, 0)]
    assert road.road_type == [odr.RoadType(
        0, 'town', 'DE', odr.SpeedLimit(0, 50))]
    lane = road.sections[0].lane_records[-1]
    assert lane.link == odr.LaneLink([-2], [])
    assert lane.speed == [odr.SpeedLimit(2, 50, 'km/h')]
    assert lane.access == [odr.AccessRule(4, 'deny', ['truck'])]
    assert road.objects == [odr.RoadObject(0, 8, 3, z_offset=0.5,
                                           type='pole', height=4)]
    assert road.structures == [
        odr.Structure('tunnel', 1, 10, 7, 'standard'),
        odr.Structure('bridge', 2, 1, 5, 'steel')]
    signal, = road.signals
    assert signal.subtype == '0'
    assert signal.attrs['value'] == '30'
    assert signal.attrs['unit'] == 'km/h'
    assert (signal.id, signal.dynamic, signal.validity) == (
        0, True, [(-1, -1)])
    assert roadmap.roads[1].signal_refs == [odr.SignalReference(
        0, 9, -1, '-', [(-2, -1)])]
    assert roadmap.junctions[0].connections == [
        odr.Connection(0, 1, 0, 'start', [(-2, -1)])]
    connection, = roadmap.junctions[0].connections
    from_lane, to_lane = connection.lane_links[0]
    source = roadmap.roads[connection.incoming_road].sections[-1]
    target = roadmap.roads[connection.connecting_road].sections[0]
    assert source.lane_records[from_lane].type == 'driving'
    assert target.lane_records[to_lane] is lane
    assert signal.validity == [(to_lane, to_lane)]
    assert roadmap.regulations is None


@pytest.mark.parametrize('maximum', ['no limit', 'undefined'])
def test_road_speed_sentinel(maximum):
    root = ET.parse(JUNCTION).getroot()
    root.find('road/type/speed').set('max', maximum)
    roadmap = odr.load(BytesIO(ET.tostring(root)))
    assert roadmap.roads[0].road_type[0].speed.max == maximum


def test_direct_junction_links_road():
    root = ET.parse(JUNCTION).getroot()
    junction = root.find('junction')
    junction.set('type', 'direct')
    conn = junction.find('connection')
    del conn.attrib['connectingRoad']
    conn.set('linkedRoad', '01')
    junction, = odr.load(BytesIO(ET.tostring(root))).junctions.values()
    connection, = junction.connections
    assert junction.type == 'direct'
    assert (connection.incoming_road, connection.connecting_road,
            connection.linked_road) == (1, None, 0)


def test_duplicate_connection_id():
    root = ET.parse(JUNCTION).getroot()
    junction = root.find('junction')
    junction.append(junction.find('connection'))
    with pytest.raises(ValueError, match="duplicate connection ID '0'"):
        odr.load(BytesIO(ET.tostring(root)))


def test_access_restriction_attribute():
    root = ET.parse(JUNCTION).getroot()
    access = root.find('.//access')
    access.remove(access.find('restriction'))
    del access.attrib['rule']
    access.set('restriction', 'simulator')
    section = odr.load(BytesIO(ET.tostring(root))).roads[0].sections[0]
    assert section.lane_records[-1].access == [
        odr.AccessRule(4, 'allow', ['simulator'])]


def test_construct_road_map_without_junctions_or_rules():
    loaded = odr.load(CURVE)
    src = loaded.roads[0]
    road = odr.Road(src.id, src.refline, src.lane_offset, src.name,
                    src.length, src.sections, 'LHT', [('key', 'value')])
    source = odr.MapSource('railway', loaded.header, (road.id,))
    assert source.junction_ids == ()
    roadmap = odr.RoadMap(loaded.header, {road.id: road}, [source])
    assert roadmap.sources == [source]
    assert roadmap.junctions == {}
    assert road.rule == 'LHT'
    assert road.user_data == [('key', 'value')]
    src_lane = road.sections[0].lane_records[-1]
    lane = odr.Lane(src_lane.id, -1, 'driving', False, 'standard',
                    src_lane.inner, src_lane.outer, src_lane.width,
                    src_lane.border)
    assert lane.link == odr.LaneLink()
    assert lane.speed == lane.access == []


def test_dump_railway_and_street(tmp_path):
    """Reload both layers and follow the street junction in the saved map."""
    roadmap = odr.load(CURVE, layer='railway')
    odr.load(JUNCTION, roadmap, layer='street', assume_aligned=True)
    path = tmp_path / 'combined.xodr'
    odr.dump(roadmap, path)

    saved = odr.load(path)
    railway, street = saved.sources
    assert (railway.layer, railway.road_ids, railway.junction_ids) == (
        'railway', (0,), ())
    assert (street.layer, street.road_ids, street.junction_ids) == (
        'street', (1, 2), (0,))
    connection, = saved.junctions[0].connections
    assert (connection.incoming_road, connection.connecting_road) == (2, 1)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
