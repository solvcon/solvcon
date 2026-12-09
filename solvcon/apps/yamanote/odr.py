# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

"""I/O and data model for the ODR files.

An ODR file (.xodr) describes a road network in XML, including
road geometry, lanes, junctions and signals.

load() reads one .xodr file into a new RoadMap or appends it to an existing
one. A RoadMap indexes roads, lanes, boundaries, junctions, signals and
roadside objects by serial. dump() writes all layers to one .xodr file.
"""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import count
import re
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET

__all__ = ['RoadMap', 'load', 'dump']

_LAYER_CODE = 'solvcon:layer'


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
    #: Distance from the lane section start, in meters; 0 in a road type.
    s_offset: float
    #: Maximum speed, or the text 'no limit' or 'undefined'.
    max: float | str
    #: Speed unit, such as km/h or mph, if specified.
    unit: str | None = None


@dataclass
class AccessRule:
    #: Distance from the lane section start, in meters.
    s_offset: float
    #: Whether the listed users are allowed or denied.
    rule: str
    #: Road user types the rule names, such as truck.
    restrictions: list[str] = field(default_factory=list)


@dataclass
class LaneLink:
    """Signed ODR lane numbers that continue a lane across its ends.

    Inside a road, the numbers refer to lanes in the adjacent section. At a
    road end linked to another road, they refer to lanes on that road.
    """

    #: Signed lane numbers of the preceding lanes.
    predecessors: list[int] = field(default_factory=list)
    #: Signed lane numbers of the following lanes.
    successors: list[int] = field(default_factory=list)


class _SerialRecord:
    #: Zero-based integer key. Each subclass names the collection it indexes.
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
    #: Lanes that continue this lane across the section ends.
    link: LaneLink = field(default_factory=LaneLink)
    #: Lane speed limits in file order.
    speed: list[SpeedLimit] = field(default_factory=list)
    #: Lane access rules in file order.
    access: list[AccessRule] = field(default_factory=list)
    #: Direct userData pairs, including OSM turn indications.
    user_data: list[tuple[str, str]] = field(default_factory=list)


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
    #: Kind of linked element, road or junction.
    element_type: str
    #: Serial of the linked road or junction in the map.
    element_id: int
    #: End of the linked road, start or end, if specified.
    contact_point: str | None = None
    #: Distance along the linked road, in meters, if specified.
    element_s: float | None = None
    #: Direction along the linked road at element_s, if specified.
    element_dir: str | None = None


@dataclass
class RoadType:
    #: Distance along the road where this type starts, in meters.
    s: float
    #: ODR road type, such as town or motorway.
    type: str
    #: Country code that qualifies the road type, if specified.
    country: str | None = None
    #: Speed limit that applies to this road type, if specified.
    speed: SpeedLimit | None = None


@dataclass
class Connection(_SerialRecord):
    """Road serials and pairs of section-local ODR lane numbers.

    The destination road is connecting_road in a common junction and
    linked_road in a direct junction.
    """

    #: Zero-based position in Junction.connections.
    id: int
    #: Serial of the road that enters the junction.
    incoming_road: int
    #: Serial of the road inside a common junction, if specified.
    connecting_road: int | None = None
    #: End of the destination road, start or end, if specified.
    contact_point: str | None = None
    #: Signed (incoming, destination) lane numbers in the sections that meet.
    lane_links: list[tuple[int, int]] = field(default_factory=list)
    #: ODR connection type, if specified.
    type: str | None = None
    #: Serial of the linked road in a direct junction, if specified.
    linked_road: int | None = None


@dataclass
class Junction(_SerialRecord):
    #: Serial used as the key in RoadMap.junctions.
    id: int
    #: Junction name from the file.
    name: str = ''
    #: ODR junction type, such as default or direct, if specified.
    type: str | None = None
    #: Connections in file order.
    connections: list[Connection] = field(default_factory=list)


@dataclass
class RoadObject(_SerialRecord):
    #: Serial used as the key in RoadMap.objects.
    id: int
    #: Distance along the road reference line, in meters.
    s: float
    #: Lateral offset from the road reference line, in meters.
    t: float
    #: Height above the road reference line, in meters.
    z_offset: float = 0.0
    #: Heading relative to the road direction, in radians.
    hdg: float = 0.0
    #: Travel direction the object applies to: +, - or none.
    orientation: str = 'none'
    #: ODR object type, such as pole or barrier.
    type: str = ''
    #: ODR object subtype, if specified.
    subtype: str | None = None
    #: Object name from the file.
    name: str = ''
    #: Extent along the object heading, in meters, if specified.
    length: float | None = None
    #: Extent across the object heading, in meters, if specified.
    width: float | None = None
    #: Object height in meters, if specified.
    height: float | None = None
    #: Radius of a round object in meters, if specified.
    radius: float | None = None


@dataclass
class Structure(_SerialRecord):
    #: Element name, bridge or tunnel.
    kind: str
    #: Serial used as the key in RoadMap.objects.
    id: int
    #: Distance along the road to the structure start, in meters.
    s: float
    #: Length along the road, in meters.
    length: float
    #: Construction type, such as steel or standard.
    type: str = ''
    #: Structure name from the file.
    name: str = ''


@dataclass
class Signal(_SerialRecord):
    #: Serial used as the key in RoadMap.signals.
    id: int
    #: Distance along the road reference line, in meters.
    s: float
    #: Lateral offset from the road reference line, in meters.
    t: float
    #: Height above the road reference line, in meters.
    z_offset: float = 0.0
    #: Heading offset from the orientation, in radians.
    h_offset: float = 0.0
    #: Country-specific signal type code, or -1 if unspecified.
    type: str = '-1'
    #: Country-specific signal subtype code, or -1 if unspecified.
    subtype: str = '-1'
    #: Country code for the type and subtype, if specified.
    country: str | None = None
    #: True if the signal changes state, like a traffic light.
    dynamic: bool = False
    #: Travel direction the signal applies to: +, - or none.
    orientation: str = '+'
    #: Signed (from, to) lane ranges the signal controls.
    validity: list[tuple[int, int]] = field(default_factory=list)
    #: Source XML attributes except id. Typed fields take precedence on dump.
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class SignalReference:
    #: Serial of the referenced signal in RoadMap.signals.
    signal_id: int
    #: Distance along this road reference line, in meters.
    s: float
    #: Lateral offset from this road reference line, in meters.
    t: float
    #: Travel direction the reference applies to: +, - or none.
    orientation: str = '+'
    #: Signed (from, to) lane ranges on this road.
    validity: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Regulation(_SerialRecord):
    #: Serial used as the key in RoadMap.regulations.
    id: int
    #: Lanelet2 regulatory element type, such as right_of_way.
    kind: str
    #: Members keyed by Lanelet2 role, such as refers or yield.
    roles: dict[str, list[Lane | Boundary | Signal]] = field(
        default_factory=dict)
    #: Signal that defines the regulation, if any.
    anchor: Signal | None = None
    #: Extra Lanelet2 tags, as text.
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
    #: Serial of the junction that contains this road, if any.
    junction: int | None = None
    #: Road or junction linked at the road start, if any.
    predecessor: RoadLink | None = None
    #: Road or junction linked at the road end, if any.
    successor: RoadLink | None = None
    #: Road types in file order.
    road_type: list[RoadType] = field(default_factory=list)
    #: Roadside objects in file order.
    objects: list[RoadObject] = field(default_factory=list)
    #: Bridges and tunnels in file order.
    structures: list[Structure] = field(default_factory=list)
    #: Signals defined on this road, in file order.
    signals: list[Signal] = field(default_factory=list)
    #: References to signals defined in the same file.
    signal_refs: list[SignalReference] = field(default_factory=list)

    @property
    def geometries(self):
        return self.refline.plan


@dataclass
class MapSource:
    #: Layer shared by these roads and junctions within one input file.
    layer: str | None
    #: Original header of this input file, retained across appends.
    header: Header
    #: Serials assigned to this file in RoadMap.roads, in file order.
    road_ids: tuple[int, ...]
    #: Serials assigned to this file in RoadMap.junctions, in file order.
    junction_ids: tuple[int, ...] = ()


@dataclass
class RoadMap:
    #: Header of the combined map, with aggregate bounds and editable name.
    header: Header
    #: Roads indexed by map-wide road serial.
    roads: dict[int, Road]
    #: One entry per layer per input file, in load order.
    sources: list[MapSource] = field(default_factory=list)
    #: Junctions indexed by map-wide junction serial.
    junctions: dict[int, Junction] = field(default_factory=dict)
    # TODO: Define how append treats explicit regulations. Append leaves them
    # unchanged, so they cover no signal from the appended file.
    #: Regulations set by the caller, keyed by serial. load() never sets them.
    #: None means none were set; a map view can derive them from signals and
    #: lane validity.
    regulations: dict[int, Regulation] | None = None

    #: Lanes indexed by map-wide lane serial.
    lanes: dict[int, Lane] = field(init=False, default_factory=dict)
    #: Roadside objects, bridges and tunnels indexed by map-wide object
    #: serial.
    objects: dict[int, RoadObject | Structure] = field(
        init=False, default_factory=dict)
    #: Signals indexed by map-wide signal serial.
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
        headers = []
        for source in self.sources:
            if not headers or headers[-1] is not source.header:
                headers.append(source.header)
        return headers


def _unique(elements):
    result, keys = [], set()
    for elem in elements:
        if 'id' not in elem.attrib:
            raise ValueError(f"ODR {elem.tag}: missing attribute 'id'")
        key = elem.attrib['id']
        if key in keys:
            raise ValueError(f'duplicate {elem.tag} ID {key!r}')
        keys.add(key)
        result.append(elem)
    return result


class _FileIds:
    """Resolve file-local references before discarding the source IDs."""

    def __init__(self, root, roadmap):
        def start(collection):
            return max(collection, default=-1) + 1

        def index(path, existing):
            elements = _unique(root.iterfind(path))
            return {elem.attrib['id']: serial for serial, elem
                    in enumerate(elements, start(existing))}

        for tag in ('object', 'bridge', 'tunnel'):
            _unique(root.iterfind('road/objects/' + tag))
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
        [_access(e) for e in elem.findall('access')], _user_data(elem))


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
    objects = elem.iterfind('objects/object')
    structures = (o for o in elem.iterfind('objects/*')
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
    for serial, conn in enumerate(_unique(elem.iterfind('connection'))):
        connecting = optional_road(conn.get('connectingRoad'))
        linked = optional_road(conn.get('linkedRoad'))
        if connecting is None and linked is None:
            raise ValueError(f"connection {conn.attrib['id']!r} has no "
                             'connectingRoad or linkedRoad')
        lane_links = [(int(link.attrib['from']), int(link.attrib['to']))
                      for link in conn.findall('laneLink')]
        connections.append(Connection(
            id=serial,
            incoming_road=_resolve(ids.roads, conn.attrib['incomingRoad'],
                                   'road'),
            connecting_road=connecting, contact_point=conn.get('contactPoint'),
            lane_links=lane_links, type=conn.get('type'), linked_road=linked))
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

    Within each file, group roads and junctions by their solvcon:layer
    userData value. Use layer for records without a tag. Each group adds a
    MapSource with the file's original header and the group's serials.
    Separate input files retain separate entries even if their layers match.

    Map records use zero-based serials per kind, except that a connection
    id is its position in Junction.connections. XML IDs only resolve
    references within one file. Lane positions and lane links keep signed
    ODR lane numbers.

    An append returns the same map and extends its bounds and user data.
    The combined header takes the newest input revision.
    The first append clears the map name and date if they still equal the
    first file's values. A name set through roadmap.label stays. The
    appended file must use the map's geoReference and offset; a missing
    offset counts as zero. If neither has a geoReference, pass
    assume_aligned=True, and only when the local coordinates align. A
    failed append leaves the map unchanged.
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
    roads, road_ids = _indexed(root, 'road', _road, ids, layer)
    junctions, junction_ids = _indexed(root, 'junction', _junction, ids, layer)
    layers = dict.fromkeys((*road_ids, *junction_ids)) or [layer]
    sources = [MapSource(name, header, tuple(road_ids.get(name, ())),
                         tuple(junction_ids.get(name, ()))) for name in layers]
    incoming = RoadMap(deepcopy(header), roads, sources, junctions)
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
    current.rev_major, current.rev_minor = max(
        (current.rev_major, current.rev_minor),
        (header.rev_major, header.rev_minor))
    for name, extreme in (('north', max), ('south', min),
                          ('east', max), ('west', min)):
        value = getattr(header, name)
        if value is not None:
            current = getattr(roadmap.header, name)
            if current is not None:
                value = extreme(current, value)
            setattr(roadmap.header, name, value)
    if (roadmap.sources and
            roadmap.sources[0].header is roadmap.sources[-1].header):
        first = roadmap.sources[0].header
        if not roadmap._label_set and roadmap.header.name == first.name:
            roadmap.header.name = ''
        if roadmap.header.date == first.date:
            roadmap.header.date = ''
    roadmap.header.user_data.extend(header.user_data)
    roadmap.sources.extend(sources)
    roadmap.roads.update(roads)
    roadmap.junctions.update(junctions)
    roadmap.lanes.update(incoming.lanes)
    roadmap.objects.update(incoming.objects)
    roadmap.signals.update(incoming.signals)
    roadmap.boundaries.update(incoming.boundaries)
    return roadmap


def _indexed(root, tag, read, ids, default_layer):
    records = {}
    by_layer = {}
    for elem in root.findall(tag):
        try:
            labels = elem.findall(f"userData[@code='{_LAYER_CODE}']")
            if len(labels) > 1:
                raise ValueError(f'duplicate {_LAYER_CODE} tag')
            layer = default_layer
            if labels:
                layer = labels[0].attrib['value']
                elem.remove(labels[0])
            record = read(elem, ids)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"ODR {tag} {elem.get('id')!r}: "
                             f"{_error_detail(exc)}") from exc
        records[record.id] = record
        by_layer.setdefault(layer, []).append(record.id)
    return records, by_layer


def _child(parent, tag, /, **attrs):
    values = {key: str(value) for key, value in attrs.items()
              if value is not None}
    return ET.SubElement(parent, tag, values)


def _write_user_data(parent, pairs):
    for code, value in pairs:
        _child(parent, 'userData', code=code, value=value)


def _write_header(root, header):
    elem = _child(root, 'header', revMajor=header.rev_major,
                  revMinor=header.rev_minor, name=header.name,
                  version=header.version or None, date=header.date or None,
                  vendor=header.vendor or None, north=header.north,
                  south=header.south, east=header.east, west=header.west)
    if header.geo_reference is not None:
        _child(elem, 'geoReference')
    if header.offset is not None:
        x, y, z, hdg = header.offset
        _child(elem, 'offset', x=x, y=y, z=z, hdg=hdg)
    _write_user_data(elem, header.user_data)


def _write_geometry(plan, geom):
    elem = _child(plan, 'geometry', s=geom.s0, x=geom.x0, y=geom.y0,
                  hdg=geom.hdg0, length=geom.length)
    if isinstance(geom, Line):
        _child(elem, 'line')
    elif isinstance(geom, Arc):
        _child(elem, 'arc', curvature=geom.curvature)
    elif isinstance(geom, Spiral):
        _child(elem, 'spiral', curvStart=geom.curv_start,
               curvEnd=geom.curv_end)
    elif isinstance(geom, Poly3):
        _child(elem, 'poly3', a=geom.a, b=geom.b, c=geom.c, d=geom.d)
    elif isinstance(geom, ParamPoly3):
        _child(elem, 'paramPoly3', aU=geom.a_u, bU=geom.b_u,
               cU=geom.c_u, dU=geom.d_u, aV=geom.a_v, bV=geom.b_v,
               cV=geom.c_v, dV=geom.d_v, pRange=geom.p_range)
    else:
        raise TypeError(f'unknown plan geometry {type(geom).__name__}')


def _write_profile(parent, tag, start, poly):
    for s0, a, b, c, d in poly.segs:
        _child(parent, tag, **{start: s0}, a=a, b=b, c=c, d=d)


def _write_lane(parent, lane, revision):
    elem = _child(parent, 'lane', id=lane.odr_id, type=lane.type,
                  level=str(lane.level).lower())
    if lane.direction != 'standard':
        if revision < (1, 8):
            raise ValueError('lane direction requires OpenDRIVE 1.8')
        elem.set('direction', lane.direction)
    if lane.link.predecessors or lane.link.successors:
        link = _child(elem, 'link')
        for key in lane.link.predecessors:
            _child(link, 'predecessor', id=key)
        for key in lane.link.successors:
            _child(link, 'successor', id=key)
    _write_profile(elem, 'width', 'sOffset', lane.width)
    _write_profile(elem, 'border', 'sOffset', lane.border)
    for mark in lane.outer.marks:
        _child(elem, 'roadMark', sOffset=mark.s_offset, type=mark.type,
               weight=mark.weight, color=mark.color, material=mark.material,
               width=mark.width, laneChange=mark.lane_change,
               height=mark.height)
    for speed in lane.speed:
        _child(elem, 'speed', sOffset=speed.s_offset, max=speed.max,
               unit=speed.unit)
    for rule in lane.access:
        if revision < (1, 8):
            if len(rule.restrictions) > 1 or (
                    not rule.restrictions and revision >= (1, 5)):
                raise ValueError('grouped or empty lane access restrictions '
                                 'require OpenDRIVE 1.8')
            if revision == (1, 4) and rule.rule != 'allow':
                raise ValueError('lane access rule requires OpenDRIVE 1.5')
            _child(elem, 'access', sOffset=rule.s_offset,
                   rule=rule.rule if revision >= (1, 5) else None,
                   restriction=next(iter(rule.restrictions), None))
        else:
            access = _child(elem, 'access', sOffset=rule.s_offset,
                            rule=rule.rule)
            for restriction in rule.restrictions:
                _child(access, 'restriction', type=restriction)
    _write_user_data(elem, lane.user_data)


def _write_lanes(parent, road, revision):
    lanes = _child(parent, 'lanes')
    _write_profile(lanes, 'laneOffset', 's', road.lane_offset)
    for section in road.sections:
        if 0 not in section.lane_records:
            raise ValueError(f'road {road.id} lane section at {section.s0} '
                             'has no center lane')
        elem = _child(lanes, 'laneSection', s=section.s0)
        if section.single_side is not None:
            elem.set('singleSide', str(section.single_side).lower())
        groups = {}
        for key in sorted(section.lane_records, reverse=True):
            side = 'left' if key > 0 else 'right' if key < 0 else 'center'
            if side not in groups:
                groups[side] = _child(elem, side)
            _write_lane(groups[side], section.lane_records[key], revision)


def _write_objects(parent, road):
    objects = _child(parent, 'objects')
    for obj in road.objects:
        _child(objects, 'object', id=obj.id, type=obj.type or None,
               subtype=obj.subtype, name=obj.name or None, s=obj.s, t=obj.t,
               orientation=obj.orientation, zOffset=obj.z_offset, hdg=obj.hdg,
               length=obj.length, width=obj.width, height=obj.height,
               radius=obj.radius)
    for obj in sorted(road.structures, key=lambda st: st.kind != 'tunnel'):
        _child(objects, obj.kind, id=obj.id, s=obj.s, length=obj.length,
               type=obj.type or None, name=obj.name or None)


def _write_validity(parent, ranges):
    for first, last in ranges:
        _child(parent, 'validity', fromLane=first, toLane=last)


def _write_signals(parent, road):
    signals = _child(parent, 'signals')
    for sig in road.signals:
        attrs = sig.attrs.copy()
        attrs.update(id=sig.id, s=sig.s, t=sig.t, zOffset=sig.z_offset,
                     hOffset=sig.h_offset, type=sig.type, subtype=sig.subtype,
                     country=sig.country, orientation=sig.orientation,
                     dynamic='yes' if sig.dynamic else 'no')
        _write_validity(_child(signals, 'signal', **attrs), sig.validity)
    for ref in road.signal_refs:
        elem = _child(signals, 'signalReference', id=ref.signal_id,
                      s=ref.s, t=ref.t, orientation=ref.orientation)
        _write_validity(elem, ref.validity)


def _write_road(root, road, revision, layer):
    if revision == (1, 4) and road.rule != 'RHT':
        raise ValueError('road traffic rule requires OpenDRIVE 1.5')
    elem = _child(root, 'road', id=road.id, name=road.name, length=road.length,
                  junction=-1 if road.junction is None else road.junction,
                  rule=road.rule if revision >= (1, 5) else None)
    if road.predecessor or road.successor:
        link = _child(elem, 'link')
        for tag, target in (('predecessor', road.predecessor),
                            ('successor', road.successor)):
            if target is not None:
                _child(link, tag, elementType=target.element_type,
                       elementId=target.element_id,
                       contactPoint=target.contact_point,
                       elementS=target.element_s,
                       elementDir=target.element_dir)
    for rt in road.road_type:
        item = _child(elem, 'type', s=rt.s, type=rt.type, country=rt.country)
        if rt.speed is not None:
            maximum = rt.speed.max
            if revision == (1, 4) and isinstance(maximum, float):
                if not maximum.is_integer():
                    raise ValueError('OpenDRIVE 1.4 requires an integer '
                                     'road speed limit')
                maximum = int(maximum)
            _child(item, 'speed', max=maximum, unit=rt.speed.unit)

    plan = _child(elem, 'planView')
    for geom in road.geometries:
        _write_geometry(plan, geom)
    for group, tag, poly in (
            ('elevationProfile', 'elevation', road.refline.elevation),
            ('lateralProfile', 'superelevation', road.refline.superelevation)):
        if poly.segs:
            _write_profile(_child(elem, group), tag, 's', poly)
    _write_lanes(elem, road, revision)
    if road.objects or road.structures:
        _write_objects(elem, road)
    if road.signals or road.signal_refs:
        _write_signals(elem, road)
    _write_user_data(elem, road.user_data)
    if layer is not None:
        _child(elem, 'userData', code=_LAYER_CODE, value=layer)


def _write_junction(root, junction, layer):
    elem = _child(root, 'junction', id=junction.id, name=junction.name,
                  type=junction.type)
    for conn in junction.connections:
        item = _child(elem, 'connection', id=conn.id, type=conn.type,
                      incomingRoad=conn.incoming_road,
                      connectingRoad=conn.connecting_road,
                      linkedRoad=conn.linked_road,
                      contactPoint=conn.contact_point)
        for src, dst in conn.lane_links:
            _child(item, 'laneLink', **{'from': src, 'to': dst})
    if layer is not None:
        _child(elem, 'userData', code=_LAYER_CODE, value=layer)


def dump(roadmap: RoadMap, path) -> None:
    """Write the combined map to a .xodr path or binary stream.

    Use map serials as XML IDs and signed lane numbers within sections.
    The output contains the combined header and the OpenDRIVE records held
    by the map. Roads and junctions carry their layer in solvcon:layer
    userData. Reloading groups them by layer under the combined header.
    """
    revision = (roadmap.header.rev_major, roadmap.header.rev_minor)
    if revision < (1, 4):
        raise ValueError('writing requires OpenDRIVE 1.4 or later')
    root = ET.Element('OpenDRIVE')
    _write_header(root, roadmap.header)
    road_layers = {key: src.layer for src in roadmap.sources
                   for key in src.road_ids}
    junction_layers = {key: src.layer for src in roadmap.sources
                       for key in src.junction_ids}
    for road in roadmap.roads.values():
        _write_road(root, road, revision, road_layers.get(road.id))
    for junction in roadmap.junctions.values():
        _write_junction(root, junction, junction_layers.get(junction.id))
    ET.indent(root)
    header = root[0]
    # ElementTree has no CDATA nodes. Use the DOM only for the small header.
    with minidom.parseString(ET.tostring(header)) as doc:
        projection = roadmap.header.geo_reference
        if projection is not None:
            geo, = doc.getElementsByTagName('geoReference')
            for part in re.split(r'(?<=\]\])(?=>)', projection):
                geo.appendChild(doc.createCDATASection(part))
        header_xml = doc.documentElement.toxml(encoding='utf-8')

    target = nullcontext(path) if hasattr(path, 'write') else open(path, 'wb')
    with target as stream:
        stream.write(b'<?xml version="1.0" encoding="utf-8"?>\n'
                     b'<OpenDRIVE>\n  ')
        stream.write(header_xml)
        stream.write(header.tail.encode('utf-8'))
        for elem in root[1:]:
            ET.ElementTree(elem).write(stream, encoding='utf-8')
        stream.write(b'</OpenDRIVE>\n')


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
