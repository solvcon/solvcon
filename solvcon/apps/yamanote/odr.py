# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Read a self-contained ODR file into road and lane records."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import count
import xml.etree.ElementTree as ET

__all__ = ['RoadMap', 'load']


@dataclass
class PlanGeom:
    """Use meters for position and length, and radians for heading."""

    s0: float
    length: float
    x0: float
    y0: float
    hdg0: float


@dataclass
class Line(PlanGeom):
    pass


@dataclass
class Arc(PlanGeom):
    curvature: float


@dataclass
class Spiral(PlanGeom):
    curv_start: float
    curv_end: float


@dataclass
class Poly3(PlanGeom):
    a: float
    b: float
    c: float
    d: float


@dataclass
class ParamPoly3(PlanGeom):
    a_u: float
    b_u: float
    c_u: float
    d_u: float
    a_v: float
    b_v: float
    c_v: float
    d_v: float
    p_range: str | None


@dataclass
class PiecewisePoly3:
    """Keep (start, a, b, c, d) in file order for each polynomial."""

    segs: list[tuple[float, float, float, float, float]] = field(
        default_factory=list)


@dataclass
class RefLine:
    """Measure profile starts along the road reference line in meters."""

    plan: list[PlanGeom]
    elevation: PiecewisePoly3
    superelevation: PiecewisePoly3


@dataclass
class Header:
    rev_major: int
    rev_minor: int
    name: str
    geo_reference: str | None = None
    offset: tuple[float, float, float, float] | None = None
    version: str = ''
    date: str = ''
    vendor: str = ''
    north: float | None = None
    south: float | None = None
    east: float | None = None
    west: float | None = None
    user_data: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class MarkSegment:
    s_offset: float
    type: str = 'none'
    weight: str | None = None
    color: str | None = None
    material: str | None = None
    width: float | None = None
    lane_change: str | None = None
    height: float | None = None


class _SerialRecord:
    id: int

    @property
    def serial_id(self) -> int:
        """Return the integer key assigned within this record's collection."""
        return self.id


@dataclass
class Boundary(_SerialRecord):
    """Share a lane edge with markings measured from the section start."""

    id: int
    marks: list[MarkSegment] = field(default_factory=list)


@dataclass
class Lane(_SerialRecord):
    id: int
    odr_id: int
    type: str
    level: bool
    direction: str
    inner: Boundary
    outer: Boundary
    width: PiecewisePoly3
    border: PiecewisePoly3


@dataclass
class LaneSection:
    s0: float
    center: Boundary
    lane_records: dict[int, Lane]
    single_side: bool | None = None

    @property
    def lanes(self) -> dict[int, str]:
        """Return lane types by signed lane ID, including the center lane."""
        return {key: lane.type for key, lane in self.lane_records.items()}


@dataclass
class Road(_SerialRecord):
    id: int
    refline: RefLine
    lane_offset: PiecewisePoly3
    name: str = ''
    length: float = 0.0
    sections: list[LaneSection] = field(default_factory=list)
    rule: str = 'RHT'
    user_data: list[tuple[str, str]] = field(default_factory=list)

    @property
    def geometries(self):
        return self.refline.plan


@dataclass
class MapSource:
    layer: str | None
    header: Header
    road_ids: tuple[int, ...]


@dataclass
class RoadMap:
    header: Header
    roads: dict[int, Road]
    sources: list[MapSource] = field(default_factory=list)

    lanes: dict[int, Lane] = field(init=False, default_factory=dict)
    boundaries: dict[int, Boundary] = field(init=False, default_factory=dict)
    _label_set: bool = field(init=False, default=False, repr=False)

    def __post_init__(self):
        for road in self.roads.values():
            for section in road.sections:
                self.boundaries[section.center.id] = section.center
                for lane in section.lane_records.values():
                    self.lanes[lane.id] = lane
                    self.boundaries[lane.outer.id] = lane.outer

    @property
    def label(self) -> str:
        return self.header.name

    @label.setter
    def label(self, value: str):
        self.header.name = value
        self._label_set = True

    @property
    def source_headers(self) -> list[Header]:
        return [source.header for source in self.sources]


def _identified(elements):
    for elem in elements:
        if 'id' not in elem.attrib:
            raise ValueError(f"ODR {elem.tag}: missing attribute 'id'")
        yield elem


class _FileIds:
    """Assign map serials to roads, lanes and boundaries in one file."""

    def __init__(self, root, roadmap):
        def start(collection):
            return max(collection, default=-1) + 1

        def index(path, existing):
            result = {}
            elements = _identified(root.iterfind(path))
            for serial, elem in enumerate(elements, start(existing)):
                key = elem.attrib['id']
                if key in result:
                    raise ValueError(f'duplicate {elem.tag} ID {key!r}')
                result[key] = serial
            return result

        self.roads = index('road', roadmap.roads)
        self.lanes = count(start(roadmap.lanes))
        self.boundaries = count(start(roadmap.boundaries))


def _floats(elem, *names):
    return tuple(float(elem.attrib[name]) for name in names)


def _number(elem, name, default=None):
    value = elem.get(name)
    return default if value is None else float(value)


def _geometry(elem) -> PlanGeom:
    base = _floats(elem, 's', 'length', 'x', 'y', 'hdg')
    shapes = [child for child in elem
              if child.tag not in ('userData', 'dataQuality')]
    if len(shapes) != 1:
        raise ValueError('expected one shape per <geometry>')
    shape = shapes[0]
    if shape.tag == 'line':
        return Line(*base)
    if shape.tag == 'arc':
        return Arc(*base, float(shape.attrib['curvature']))
    if shape.tag == 'spiral':
        return Spiral(*base, *_floats(shape, 'curvStart', 'curvEnd'))
    if shape.tag == 'poly3':
        return Poly3(*base, *_floats(shape, 'a', 'b', 'c', 'd'))
    if shape.tag == 'paramPoly3':
        coeffs = _floats(shape, 'aU', 'bU', 'cU', 'dU', 'aV', 'bV', 'cV',
                         'dV')
        return ParamPoly3(*base, *coeffs, shape.get('pRange'))
    raise ValueError(f'unknown plan geometry <{shape.tag}>')


def _profile(elem, path, start):
    return PiecewisePoly3([_floats(part, start, 'a', 'b', 'c', 'd')
                           for part in elem.findall(path)])


def _user_data(elem):
    return [(item.get('code', ''), item.get('value', ''))
            for item in elem.findall('userData')]


def _marks(elem):
    return [MarkSegment(
        float(mark.attrib['sOffset']), mark.attrib['type'],
        weight=mark.get('weight'), color=mark.get('color'),
        material=mark.get('material'), width=_number(mark, 'width'),
        lane_change=mark.get('laneChange'), height=_number(mark, 'height'))
        for mark in elem.findall('roadMark')]


def _lane(elem, serial, lane_id, inner, outer):
    # TODO: Preserve lane <userData> so the ODR writer can restore osm:turn
    # tags. The reader currently drops them when constructing a Lane.
    level = elem.get('level') in ('true', '1')
    return Lane(
        serial, lane_id, elem.attrib['type'], level,
        elem.get('direction', 'standard'), inner, outer,
        _profile(elem, 'width', 'sOffset'),
        _profile(elem, 'border', 'sOffset'))


def _section(elem, ids):
    center = Boundary(next(ids.boundaries))
    lanes = {}
    for side in ('center', 'left', 'right'):
        inner = center
        elements = elem.findall(f'{side}/lane')
        for item in sorted(elements, key=lambda e: abs(int(e.attrib['id']))):
            lane_id = int(item.attrib['id'])
            if lane_id in lanes:
                raise ValueError(f'duplicate lane ID {lane_id}')
            if ((side == 'left' and lane_id <= 0) or
                    (side == 'right' and lane_id >= 0) or
                    (side == 'center' and lane_id != 0)):
                raise ValueError(f'lane {lane_id} on wrong side {side}')
            outer = Boundary(next(ids.boundaries)) if lane_id else center
            outer.marks = _marks(item)
            lanes[lane_id] = _lane(item, next(ids.lanes), lane_id, inner,
                                   outer)
            inner = outer
    single_side = elem.get('singleSide')
    return LaneSection(float(elem.attrib['s']), center, lanes,
                       None if single_side is None else
                       single_side in ('true', '1'))


def _road(elem, ids):
    road_id = ids.roads[elem.attrib['id']]
    plan = [_geometry(g) for g in elem.findall('planView/geometry')]
    if not plan:
        raise ValueError('missing plan-view geometry')
    refline = RefLine(
        plan, _profile(elem, 'elevationProfile/elevation', 's'),
        _profile(elem, 'lateralProfile/superelevation', 's'))
    sections = elem.findall('lanes/laneSection')
    return Road(
        id=road_id, name=elem.get('name', ''),
        length=float(elem.attrib['length']),
        rule=elem.get('rule', 'RHT'), refline=refline,
        lane_offset=_profile(elem, 'lanes/laneOffset', 's'),
        sections=[_section(s, ids) for s in sections],
        user_data=_user_data(elem))


def _header(elem):
    if elem is None:
        raise ValueError('missing <header>')
    offset = elem.find('offset')
    geo = (elem.findtext('geoReference') or '').strip()
    return Header(int(elem.attrib['revMajor']), int(elem.attrib['revMinor']),
                  elem.get('name', ''), geo_reference=geo or None,
                  offset=(None if offset is None else
                          _floats(offset, 'x', 'y', 'z', 'hdg')),
                  version=elem.get('version', ''),
                  date=elem.get('date', ''), vendor=elem.get('vendor', ''),
                  north=_number(elem, 'north'), south=_number(elem, 'south'),
                  east=_number(elem, 'east'), west=_number(elem, 'west'),
                  user_data=_user_data(elem))


def _error_detail(exc):
    if isinstance(exc, KeyError):
        return f'missing attribute {exc.args[0]!r}'
    return str(exc)


def load(path, roadmap: RoadMap | None = None, *,
         layer: str | None = None, assume_aligned: bool = False) -> RoadMap:
    """Read a self-contained .xodr file into a new or existing RoadMap.

    Each source records its layer, header and road IDs.
    Files with the same layer remain separate entries in load order.
    Append extends the map bounds and user data and returns the same map.
    The combined map drops the name and date inherited from the first file.
    Both files must use the same coordinate frame. If both files omit the
    geographic reference, pass assume_aligned=True only when their local
    coordinates are known to align. Offsets must still match.
    Map records use zero-based serials per kind. XML IDs are local to each
    input file. Lane positions retain signed ODR lane numbers.
    Set roadmap.label to name the combined map. A failed append is atomic.
    """
    root = ET.parse(path).getroot()
    if root.tag != 'OpenDRIVE':
        raise ValueError(f'expected an ODR document, found <{root.tag}>')
    includes = set(root.iter('include'))
    if includes.difference(root.findall('.//userData//include')):
        raise ValueError('external ODR includes are unsupported')
    try:
        header = _header(root.find('header'))
    except (ValueError, KeyError) as exc:
        raise ValueError(f'ODR header: {_error_detail(exc)}') from exc
    ids = _FileIds(root, roadmap or RoadMap(header, {}))
    roads = _indexed(root, 'road', _road, ids)
    source = MapSource(layer, header, tuple(roads))
    incoming = RoadMap(deepcopy(header), roads, sources=[source])
    if roadmap is None:
        return incoming

    # TODO: To support different projections or offsets, transform incoming
    # geometry and bounds into the RoadMap's coordinates before appending.
    identity = (0.0, 0.0, 0.0, 0.0)
    current = roadmap.header
    if (header.geo_reference != current.geo_reference or
            (header.offset or identity) != (current.offset or identity)):
        raise ValueError('cannot append ODR maps with different frames')
    if header.geo_reference is None and not assume_aligned:
        raise ValueError('both maps lack a geoReference; confirm they share '
                         'local coordinates with assume_aligned=True')
    for name, extreme in (('north', max), ('south', min),
                          ('east', max), ('west', min)):
        value = getattr(header, name)
        if value is not None:
            current = getattr(roadmap.header, name)
            if current is not None:
                value = extreme(current, value)
            setattr(roadmap.header, name, value)
    if len(roadmap.sources) == 1:
        first = roadmap.sources[0].header
        if not roadmap._label_set and roadmap.header.name == first.name:
            roadmap.header.name = ''
        if roadmap.header.date == first.date:
            roadmap.header.date = ''
    roadmap.header.user_data.extend(header.user_data)
    roadmap.sources.append(source)
    roadmap.roads.update(roads)
    roadmap.lanes.update(incoming.lanes)
    roadmap.boundaries.update(incoming.boundaries)
    return roadmap


def _indexed(root, tag, read, ids):
    records = {}
    for elem in root.findall(tag):
        try:
            record = read(elem, ids)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"ODR {tag} {elem.get('id')!r}: "
                             f"{_error_detail(exc)}") from exc
        records[record.id] = record
    return records

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
