# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""Read a self-contained ODR file into road and junction records."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import count
import xml.etree.ElementTree as ET

__all__ = ['RoadMap', 'load']


@dataclass
class PlanGeom:
    """Use meters for position and length, and radians for heading."""

    #: Distance along the road to the segment start, in meters.
    s0: float
    #: Segment length along the reference line, in meters.
    length: float
    #: Inertial x coordinate at the segment start, in meters.
    x0: float
    #: Inertial y coordinate at the segment start, in meters.
    y0: float
    #: Heading at the segment start, in radians from the x axis.
    hdg0: float


@dataclass
class Line(PlanGeom):
    pass


@dataclass
class Arc(PlanGeom):
    #: Signed curvature in inverse meters. Positive turns left.
    curvature: float


@dataclass
class Spiral(PlanGeom):
    #: Signed curvature at the spiral start, in inverse meters.
    curv_start: float
    #: Signed curvature at the spiral end, in inverse meters.
    curv_end: float


@dataclass
class Poly3(PlanGeom):
    #: Constant coefficient of the local lateral coordinate v(u).
    a: float
    #: Linear coefficient of the local lateral coordinate v(u).
    b: float
    #: Quadratic coefficient of the local lateral coordinate v(u).
    c: float
    #: Cubic coefficient of the local lateral coordinate v(u).
    d: float


@dataclass
class ParamPoly3(PlanGeom):
    #: Constant coefficient of the local coordinate u(p).
    a_u: float
    #: Linear coefficient of the local coordinate u(p).
    b_u: float
    #: Quadratic coefficient of the local coordinate u(p).
    c_u: float
    #: Cubic coefficient of the local coordinate u(p).
    d_u: float
    #: Constant coefficient of the local coordinate v(p).
    a_v: float
    #: Linear coefficient of the local coordinate v(p).
    b_v: float
    #: Quadratic coefficient of the local coordinate v(p).
    c_v: float
    #: Cubic coefficient of the local coordinate v(p).
    d_v: float
    #: Parameter range from the file, either ``normalized`` or ``arcLength``.
    p_range: str | None


@dataclass
class PiecewisePoly3:
    """Keep (start, a, b, c, d) in file order for each polynomial."""

    #: Ordered (start, a, b, c, d) tuples. Each cubic uses distance from start.
    segs: list[tuple[float, float, float, float, float]] = field(
        default_factory=list)


@dataclass
class RefLine:
    """Measure profile starts along the road reference line in meters."""

    #: Horizontal geometry segments in file order.
    plan: list[PlanGeom]
    #: Height in meters as a function of distance along the road.
    elevation: PiecewisePoly3
    #: Road bank angle in radians as a function of distance along the road.
    superelevation: PiecewisePoly3


@dataclass
class Header:
    #: Major revision of the ODR format.
    rev_major: int
    #: Minor revision of the ODR format.
    rev_minor: int
    #: Map name from the file or the label of the combined map.
    name: str
    #: Projection text from the geoReference element, if present.
    geo_reference: str | None = None
    #: Header translation (x, y, z) in meters and heading in radians.
    offset: tuple[float, float, float, float] | None = None
    #: Dataset version supplied by the producer.
    version: str = ''
    #: Dataset date as text supplied by the producer.
    date: str = ''
    #: Name of the dataset producer.
    vendor: str = ''
    #: Maximum y coordinate of the map bounds, in meters.
    north: float | None = None
    #: Minimum y coordinate of the map bounds, in meters.
    south: float | None = None
    #: Maximum x coordinate of the map bounds, in meters.
    east: float | None = None
    #: Minimum x coordinate of the map bounds, in meters.
    west: float | None = None
    #: Direct userData (code, value) pairs in document order.
    user_data: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class MarkSegment:
    #: Distance from the lane section start to the marking start, in meters.
    s_offset: float
    #: ODR marking pattern, such as solid or broken.
    type: str = 'none'
    #: Marking weight, such as standard or bold.
    weight: str | None = None
    #: Marking color from the roadMark element.
    color: str | None = None
    #: Surface material of the marking.
    material: str | None = None
    #: Total marking width in meters.
    width: float | None = None
    #: Permitted crossing direction in terms of signed lane numbers.
    lane_change: str | None = None
    #: Marking height above the road surface, in meters.
    height: float | None = None


@dataclass
class SpeedLimit:
    s_offset: float
    max: float | str
    unit: str | None = None


@dataclass
class AccessRule:
    s_offset: float
    rule: str
    restrictions: list[str] = field(default_factory=list)


@dataclass
class LaneLink:
    """ODR lane numbers in the preceding and following sections."""

    predecessors: list[int] = field(default_factory=list)
    successors: list[int] = field(default_factory=list)


class _SerialRecord:
    #: Zero-based serial within this type of record in the map.
    id: int

    @property
    def serial_id(self) -> int:
        """Return the integer key assigned within this record's collection."""
        return self.id


@dataclass
class Boundary(_SerialRecord):
    """Share a lane edge with markings measured from the section start."""

    #: Serial used as the key in RoadMap.boundaries.
    id: int
    #: Markings on the shared edge, in file order.
    marks: list[MarkSegment] = field(default_factory=list)


@dataclass
class Lane(_SerialRecord):
    #: Serial used as the key in RoadMap.lanes.
    id: int
    #: Signed lane number within this section (left > 0, center = 0).
    odr_id: int
    #: ODR lane use, such as driving, biking or rail.
    type: str
    #: True if road superelevation does not apply to this lane.
    level: bool
    #: Travel direction relative to the standard direction for this lane.
    direction: str
    #: Boundary toward the center lane.
    inner: Boundary
    #: Boundary away from the center lane.
    outer: Boundary
    #: Lane width in meters, with segment starts relative to the section.
    width: PiecewisePoly3
    #: Outer border position in lateral meters from the road reference line.
    border: PiecewisePoly3
    link: LaneLink = field(default_factory=LaneLink)
    speed: list[SpeedLimit] = field(default_factory=list)
    access: list[AccessRule] = field(default_factory=list)


@dataclass
class LaneSection:
    #: Distance along the road to the start of the lane section, in meters.
    s0: float
    #: Boundary shared by the innermost lanes at the lane centerline.
    center: Boundary
    #: Lanes keyed by signed section-local ODR lane number.
    lane_records: dict[int, Lane]
    #: Whether this section describes one side only, if specified.
    single_side: bool | None = None

    @property
    def lanes(self) -> dict[int, str]:
        """Return lane types by signed lane ID, including the center lane."""
        return {key: lane.type for key, lane in self.lane_records.items()}


@dataclass
class RoadLink:
    element_type: str
    element_id: int
    contact_point: str | None = None
    element_s: float | None = None
    element_dir: str | None = None


@dataclass
class RoadType:
    s: float
    type: str
    country: str | None = None
    speed: SpeedLimit | None = None


@dataclass
class Connection(_SerialRecord):
    """Road serials and pairs of section-local ODR lane numbers."""

    id: int
    incoming_road: int
    connecting_road: int | None = None
    contact_point: str | None = None
    lane_links: list[tuple[int, int]] = field(default_factory=list)
    type: str | None = None
    linked_road: int | None = None


@dataclass
class Junction(_SerialRecord):
    id: int
    name: str = ''
    type: str | None = None
    connections: list[Connection] = field(default_factory=list)


@dataclass
class RoadObject(_SerialRecord):
    id: int
    s: float
    t: float
    z_offset: float = 0.0
    hdg: float = 0.0
    orientation: str = 'none'
    type: str = ''
    subtype: str | None = None
    name: str = ''
    length: float | None = None
    width: float | None = None
    height: float | None = None
    radius: float | None = None


@dataclass
class Structure(_SerialRecord):
    kind: str
    id: int
    s: float
    length: float
    type: str = ''
    name: str = ''


@dataclass
class Signal(_SerialRecord):
    id: int
    s: float
    t: float
    z_offset: float = 0.0
    h_offset: float = 0.0
    type: str = '-1'
    subtype: str = '-1'
    country: str | None = None
    dynamic: bool = False
    orientation: str = '+'
    validity: list[tuple[int, int]] = field(default_factory=list)
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class SignalReference:
    signal_id: int
    s: float
    t: float
    orientation: str = '+'
    validity: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Regulation(_SerialRecord):
    id: int
    kind: str
    roles: dict[str, list[Lane | Boundary | Signal]] = field(
        default_factory=dict)
    anchor: Signal | None = None
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class Road(_SerialRecord):
    #: Serial used as the key in RoadMap.roads.
    id: int
    #: Reference line that sets the road geometry and profile coordinates.
    refline: RefLine
    #: Lateral shift of the lane centerline from the reference line, in meters.
    lane_offset: PiecewisePoly3
    #: Road name from the file.
    name: str = ''
    #: Length along the road reference line, in meters.
    length: float = 0.0
    #: Lane sections in file order.
    sections: list[LaneSection] = field(default_factory=list)
    #: Traffic rule, RHT for right-hand traffic or LHT for left-hand traffic.
    rule: str = 'RHT'
    #: Direct userData (code, value) pairs in document order.
    user_data: list[tuple[str, str]] = field(default_factory=list)
    junction: int | None = None
    predecessor: RoadLink | None = None
    successor: RoadLink | None = None
    road_type: list[RoadType] = field(default_factory=list)
    objects: list[RoadObject] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    signal_refs: list[SignalReference] = field(default_factory=list)

    @property
    def geometries(self):
        return self.refline.plan


@dataclass
class MapSource:
    #: Layer label supplied at load time. Several files can share a label.
    layer: str | None
    #: Original header of this input file, retained across appends.
    header: Header
    #: Serials assigned to this file in RoadMap.roads, in file order.
    road_ids: tuple[int, ...]
    junction_ids: tuple[int, ...]


@dataclass
class RoadMap:
    #: Header of the combined map, with aggregate bounds and editable name.
    header: Header
    #: Roads indexed by map-wide road serial.
    roads: dict[int, Road]
    junctions: dict[int, Junction] = field(default_factory=dict)
    # None lets the view derive rules from signals and lane validity.
    # TODO: Define how append handles explicit regulations. The prototype
    # view treats them as complete and skips rules for newly loaded signals.
    regulations: dict[int, Regulation] | None = None
    #: Input files in load order, including files with the same layer.
    sources: list[MapSource] = field(default_factory=list)

    #: Lanes indexed by map-wide lane serial.
    lanes: dict[int, Lane] = field(init=False, default_factory=dict)
    objects: dict[int, RoadObject | Structure] = field(
        init=False, default_factory=dict)
    signals: dict[int, Signal] = field(init=False, default_factory=dict)
    #: Shared lane edges indexed by map-wide boundary serial.
    boundaries: dict[int, Boundary] = field(init=False, default_factory=dict)
    #: Whether an explicit label should survive the next append.
    _label_set: bool = field(init=False, default=False, repr=False)

    def __post_init__(self):
        for road in self.roads.values():
            for section in road.sections:
                self.boundaries[section.center.id] = section.center
                for lane in section.lane_records.values():
                    self.lanes[lane.id] = lane
                    self.boundaries[lane.outer.id] = lane.outer
            self.objects.update((obj.id, obj) for obj in road.objects)
            self.objects.update((obj.id, obj) for obj in road.structures)
            self.signals.update((sig.id, sig) for sig in road.signals)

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
    """Resolve file-local references before discarding the source IDs."""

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
        self.junctions = index('junction', roadmap.junctions)
        self.signals = index('road/signals/signal', roadmap.signals)
        self.lanes = count(start(roadmap.lanes))
        self.objects = count(start(roadmap.objects))
        self.boundaries = count(start(roadmap.boundaries))


def _resolve(index, key, kind):
    try:
        return index[key]
    except KeyError:
        raise ValueError(f'unknown {kind} ID {key!r}') from None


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


def _road_link(elem, ids):
    if elem is None:
        return None
    kind = elem.attrib['elementType']
    if kind not in ('road', 'junction'):
        raise ValueError(f'unknown road link element type {kind!r}')
    index = ids.roads if kind == 'road' else ids.junctions
    return RoadLink(kind, _resolve(index, elem.attrib['elementId'], kind),
                    elem.get('contactPoint'), _number(elem, 'elementS'),
                    elem.get('elementDir'))


def _profile(elem, path, start):
    return PiecewisePoly3([_floats(part, start, 'a', 'b', 'c', 'd')
                           for part in elem.findall(path)])


def _user_data(elem):
    return [(item.get('code', ''), item.get('value', ''))
            for item in elem.findall('userData')]


def _speed(elem):
    maximum = elem.attrib['max']
    if maximum not in ('no limit', 'undefined'):
        maximum = float(maximum)
    return SpeedLimit(_number(elem, 'sOffset', 0.0), maximum,
                      elem.get('unit'))


def _road_type(elem):
    speed = elem.find('speed')
    return RoadType(float(elem.attrib['s']), elem.attrib['type'],
                    elem.get('country'),
                    None if speed is None else _speed(speed))


def _access(elem):
    restrictions = [item.attrib['type'] for item in elem.findall(
        'restriction')]
    if 'restriction' in elem.attrib:
        restrictions.insert(0, elem.attrib['restriction'])
    return AccessRule(float(elem.attrib['sOffset']),
                      elem.get('rule', 'allow'), restrictions)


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
    link = LaneLink(
        [int(e.attrib['id']) for e in elem.findall('link/predecessor')],
        [int(e.attrib['id']) for e in elem.findall('link/successor')])
    level = elem.get('level') in ('true', '1')
    return Lane(
        serial, lane_id, elem.attrib['type'], level,
        elem.get('direction', 'standard'), inner, outer,
        _profile(elem, 'width', 'sOffset'),
        _profile(elem, 'border', 'sOffset'),
        link, [_speed(e) for e in elem.findall('speed')],
        [_access(e) for e in elem.findall('access')])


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


def _validity(elem):
    return [(int(v.attrib['fromLane']), int(v.attrib['toLane']))
            for v in elem.findall('validity')]


def _signal(elem, ids):
    return Signal(
        ids.signals[elem.attrib['id']], *_floats(elem, 's', 't'),
        z_offset=_number(elem, 'zOffset', 0.0),
        h_offset=_number(elem, 'hOffset', 0.0),
        type=elem.get('type', '-1'), subtype=elem.get('subtype', '-1'),
        country=elem.get('country'),
        dynamic=elem.get('dynamic') in ('yes', 'true', '1'),
        orientation=elem.get('orientation', '+'), validity=_validity(elem),
        attrs={k: v for k, v in elem.attrib.items() if k != 'id'})


def _signal_ref(elem, ids):
    serial = _resolve(ids.signals, elem.attrib['id'], 'signal')
    return SignalReference(serial, *_floats(elem, 's', 't'),
                           elem.get('orientation', '+'), _validity(elem))


def _object(elem, serial):
    return RoadObject(
        serial, *_floats(elem, 's', 't'),
        z_offset=_number(elem, 'zOffset', 0.0), hdg=_number(elem, 'hdg', 0.0),
        orientation=elem.get('orientation', 'none'), type=elem.get('type', ''),
        subtype=elem.get('subtype'), name=elem.get('name', ''),
        length=_number(elem, 'length'), width=_number(elem, 'width'),
        height=_number(elem, 'height'), radius=_number(elem, 'radius'))


def _structure(elem, serial):
    return Structure(elem.tag, serial,
                     *_floats(elem, 's', 'length'), elem.get('type', ''),
                     elem.get('name', ''))


def _road(elem, ids):
    road_id = ids.roads[elem.attrib['id']]
    plan = [_geometry(g) for g in elem.findall('planView/geometry')]
    if not plan:
        raise ValueError('missing plan-view geometry')
    refline = RefLine(
        plan, _profile(elem, 'elevationProfile/elevation', 's'),
        _profile(elem, 'lateralProfile/superelevation', 's'))
    junction = elem.get('junction', '-1')
    sections = elem.findall('lanes/laneSection')
    objects = _identified(elem.iterfind('objects/object'))
    structures = _identified(o for o in elem.iterfind('objects/*')
                             if o.tag in ('bridge', 'tunnel'))
    return Road(
        id=road_id, name=elem.get('name', ''),
        length=float(elem.attrib['length']),
        junction=(None if junction == '-1' else
                  _resolve(ids.junctions, junction, 'junction')),
        rule=elem.get('rule', 'RHT'), refline=refline,
        predecessor=_road_link(elem.find('link/predecessor'), ids),
        successor=_road_link(elem.find('link/successor'), ids),
        road_type=[_road_type(t) for t in elem.findall('type')],
        lane_offset=_profile(elem, 'lanes/laneOffset', 's'),
        sections=[_section(s, ids) for s in sections],
        objects=[_object(o, next(ids.objects)) for o in objects],
        structures=[_structure(o, next(ids.objects)) for o in structures],
        signals=[_signal(s, ids) for s in elem.findall('signals/signal')],
        signal_refs=[_signal_ref(s, ids) for s in elem.findall(
            'signals/signalReference')], user_data=_user_data(elem))


def _junction(elem, ids):
    if elem.get('type') == 'crossing':
        raise ValueError('crossing junctions are unsupported')
    if (elem.get('type') == 'virtual' or
            elem.find("connection[@type='virtual']") is not None):
        raise ValueError('virtual junctions are unsupported')

    def optional_road(key):
        return None if key is None else _resolve(ids.roads, key, 'road')

    connections = []
    for serial, conn in enumerate(_identified(elem.iterfind('connection'))):
        lane_links = [(int(link.attrib['from']), int(link.attrib['to']))
                      for link in conn.findall('laneLink')]
        connections.append(Connection(
            id=serial,
            incoming_road=_resolve(ids.roads, conn.attrib['incomingRoad'],
                                   'road'),
            connecting_road=optional_road(conn.get('connectingRoad')),
            contact_point=conn.get('contactPoint'), lane_links=lane_links,
            type=conn.get('type'),
            linked_road=optional_road(conn.get('linkedRoad'))))
    return Junction(ids.junctions[elem.attrib['id']], elem.get('name', ''),
                    elem.get('type'), connections)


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

    Each source records its layer, header, road IDs and junction IDs.
    Files with the same layer remain separate entries in load order.
    Append extends the map bounds and user data and returns the same map.
    The combined map drops the name and date inherited from the first file.
    Both files must use the same coordinate frame. If both files omit the
    geographic reference, pass assume_aligned=True only when their local
    coordinates are known to align. Offsets must still match.
    Map records use zero-based serials per kind. XML IDs are local to each
    input file. Lane positions and lane links retain signed ODR lane numbers.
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
    junctions = _indexed(root, 'junction', _junction, ids)
    source = MapSource(layer, header, tuple(roads), tuple(junctions))
    incoming = RoadMap(deepcopy(header), roads, junctions, sources=[source])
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
    roadmap.junctions.update(junctions)
    roadmap.lanes.update(incoming.lanes)
    roadmap.objects.update(incoming.objects)
    roadmap.signals.update(incoming.signals)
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
