from __future__ import annotations

from pathlib import Path

import attrs
import dill
import gdstk
import numpy as np
import pytest
from femto.curves import sin
from femto.device import Device
from femto.marker import Marker
from femto.patch import PatchLayer
from femto.trench import TrenchColumn
from femto.waveguide import Waveguide
from femto.writer import GDSWriter
from femto.writer import PatchWriter
from shapely.geometry import box
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import unary_union

SAMPLE = (20.0, 15.0)


def column(x_center: float = 10.0, modes: int = 8, pitch: float = 0.080) -> TrenchColumn:
    y = SAMPLE[1] / 2 + pitch * (np.arange(modes) - (modes - 1) / 2)
    col = TrenchColumn(x_center=x_center, y_min=y[0] - pitch / 2, y_max=y[-1] + pitch / 2, length=1.0)
    col.dig_from_array([np.array([[x_center - 2, yi], [x_center + 2, yi]]) for yi in y])
    return col


def curved_column() -> TrenchColumn:
    wgs = [Waveguide(speed=20, radius=15, pitch=0.08, int_dist=0.007, samplesize=SAMPLE) for _ in range(6)]
    for i, wg in enumerate(wgs):
        wg.start([-2, 7.3 + i * 0.16, 0.035])
        wg.linear([10, 0, 0])
        wg.bend(dy=0.12, dz=0, fx=sin)
        wg.linear([22, None, None], mode='ABS')
        wg.end()
    col = TrenchColumn(x_center=8.7, y_min=7.2, y_max=8.3, length=1.0)
    col.dig_from_waveguide(wgs)
    return col


def resistors(film: Polygon, trenches: list[Polygon], ground: Polygon) -> list[Polygon]:
    """Pieces of the film between two trenches, they are isolated once the ground is removed."""
    pieces = film.difference(unary_union([*trenches, ground.buffer(0.012)]))
    return [p for p in pieces.geoms if sum(p.distance(t) < 1e-6 for t in trenches) >= 2]


def check_connections(pl: PatchLayer, num: int) -> None:
    """Each resistor is connected to its own contact, and to the ground of its column."""
    used = []
    for film, ground in zip(pl.heaters, pl.grounds):
        trenches = [t for t in pl._trenches if t.distance(film) < 1e-6]
        res = resistors(film, trenches, ground)
        for r in res:
            assert r.distance(ground) < 0.0121
            touching = [i for i, c in enumerate(pl.contacts) if c.intersects(r)]
            assert len(touching) == 1
            used.extend(touching)
    assert len(used) == num
    assert len(set(used)) == num
    assert len(pl.contacts) == num


@pytest.fixture
def param() -> dict:
    return dict(samplesize=SAMPLE, pad_pitch=0.5, pad_size=(0.35, 2.0))


@pytest.fixture
def pl(param) -> PatchLayer:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column())
    return layer


@pytest.fixture
def gc_param(tmp_path) -> dict:
    return dict(filename='testCell.pgm', laser='PHAROS', samplesize=SAMPLE, export_dir=str(tmp_path))


# PatchLayer
def test_default_values() -> None:
    layer = PatchLayer()
    assert layer.pad_pitch == 0.270
    assert layer.pad_size == (0.170, 3.500)
    assert layer.lead_width == 0.045
    assert layer.ground_width == 0.600
    assert layer.ground_side == 'right'
    assert layer.heater_layer == (1, 0)
    assert layer.contact_layer == (2, 0)
    assert layer.id == 'PL'
    assert layer.heaters == layer.contacts == layer.grounds == layer.marks == layer.ports == []


def test_from_dict_update(param) -> None:
    layer = PatchLayer.from_dict(param, pad_pitch=0.4, not_an_attribute=3)
    assert layer.samplesize == SAMPLE
    assert layer.pad_pitch == 0.4


def test_load(pl, tmp_path) -> None:
    fn = tmp_path / 'obj.pickle'
    with open(fn, 'wb') as f:
        dill.dump({a.name: getattr(pl, a.name) for a in attrs.fields(PatchLayer)}, f)
    pl2 = PatchLayer.load(fn)
    assert pl2 == pl


def test_repr(pl) -> None:
    assert repr(pl).split('@')[0] == 'PatchLayer'


@pytest.mark.parametrize('modes', [2, 3, 7, 8, 20])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_connections(modes, side) -> None:
    layer = PatchLayer(samplesize=SAMPLE)
    layer.heat_from_trenches(column(modes=modes), ground_side=side)
    layer.check()
    check_connections(layer, modes)
    assert len(layer.heaters) == len(layer.grounds) == 1

    # Ground is on the correct side and reaches both edges
    s = 1 if side == 'right' else -1
    assert all(s * (layer.grounds[0].centroid.x - x) > 0 for x, _ in layer.ports)
    assert layer.grounds[0].bounds[1] == pytest.approx(layer.pad_margin)
    assert layer.grounds[0].bounds[3] == pytest.approx(SAMPLE[1] - layer.pad_margin)


def test_connections_curved(param) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(curved_column())
    check_connections(layer, 6)


def test_independent_grounds() -> None:
    layer = PatchLayer(samplesize=SAMPLE)
    layer.heat_from_trenches([column(5.0 + 3.8 * i, modes=20) for i in range(3)])
    check_connections(layer, 60)
    assert len(layer.grounds) == 3
    for i, g in enumerate(layer.grounds):
        for other in layer.grounds[i + 1 :]:
            assert g.distance(other) >= layer.min_gap


def test_mirrored_columns() -> None:
    layer = PatchLayer(samplesize=SAMPLE)
    layer.heat_from_trenches(column(6.0), ground_side='right')
    layer.heat_from_trenches(column(14.0), ground_side='left')
    check_connections(layer, 16)


def test_heater_width(pl) -> None:
    res = resistors(pl.heaters[0], pl._trenches, pl.grounds[0])
    for r in res:
        cut = r.intersection(LineString([(10, 0), (10, 15)]))
        assert cut.length == pytest.approx(0.026, abs=1e-4)


def test_no_overlap_with_trenches(pl) -> None:
    ablated = unary_union(pl._trenches)
    for shape in pl.contacts + pl.grounds + pl.marks:
        assert shape.intersection(ablated).area < 1e-8


@pytest.mark.parametrize('remove, left', [([0], 7), ([0, 3], 6), ([7], 7), (4, 7), ([], 8)])
def test_remove(param, remove, left) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(), remove=remove)
    check_connections(layer, left)
    assert len(layer.ports) == left


def test_remove_order(pl, param) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(), remove=[0])
    assert layer.ports == pl.ports[1:]


def test_ports_sorted(pl) -> None:
    y = [p[1] for p in pl.ports]
    assert y == sorted(y)
    assert np.diff(y) == pytest.approx(0.080, abs=1e-4)


@pytest.mark.parametrize('pads', [[(3 + 1.2 * k, y) for k in range(4) for y in (1.5, 13.5)]])
def test_custom_pads(param, pads) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(), pads=pads)
    check_connections(layer, 8)
    for pad in pads:
        assert sum(c.contains(Point(pad)) for c in layer.contacts) == 1


def test_custom_pads_single_edge(param) -> None:
    pads = [(3 + 0.75 * k, 13.5) for k in range(8)]
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(), pads=pads)
    check_connections(layer, 8)


def test_custom_pads_raise(param) -> None:
    layer = PatchLayer(**param)
    with pytest.raises(ValueError):
        layer.heat_from_trenches(column(), pads=[(1, 1)])
    with pytest.raises(ValueError):
        layer.heat_from_trenches([column(5.0), column(15.0)], pads=[(1, 1)])


def test_pad_shape(param) -> None:
    hexagon = Point(3, 3).buffer(0.2, quad_segs=2)
    layer = PatchLayer(**param, pad_shape=hexagon)
    layer.heat_from_trenches(column())
    check_connections(layer, 8)
    pad = layer.add_pad((2.0, 2.0))
    assert pad.area == pytest.approx(hexagon.area)
    assert pad.centroid.coords[0] == pytest.approx((2.0, 2.0))


def test_obstacle(param) -> None:
    obstacle = box(8.0, 9.0, 9.0, 10.0)
    layer = PatchLayer(**param)
    layer.add_obstacle(obstacle)
    layer.heat_from_trenches(column())
    check_connections(layer, 8)
    assert all(c.intersection(obstacle).area < 1e-9 for c in layer.contacts)


def test_pads_do_not_fit() -> None:
    cols = [column(5.0 + 3.8 * i, modes=20) for i in range(2)]
    layer = PatchLayer(samplesize=SAMPLE, pad_pitch=0.4)
    with pytest.raises(ValueError, match='largest pad pitch') as err:
        layer.heat_from_trenches(cols)

    # Object is not modified, and the suggested value works
    assert layer.heaters == layer.contacts == layer.grounds == layer.ports == []
    layer.pad_pitch = float(str(err.value).split(' mm.')[-2].split()[-1])
    layer.heat_from_trenches(cols)
    check_connections(layer, 40)


def test_heat_raise(param) -> None:
    layer = PatchLayer(**param)
    with pytest.raises(ValueError):
        layer.heat_from_trenches([column(), 'column'])
    with pytest.raises(ValueError):
        layer.heat_from_trenches(TrenchColumn(x_center=5, y_min=1, y_max=2))
    with pytest.raises(ValueError):
        layer.heat_from_trenches(column(), ground_side='top')
    with pytest.raises(ValueError):
        PatchLayer(**param, ground_side='top')


def test_sample_too_small() -> None:
    layer = PatchLayer(samplesize=(20.0, 9.0))
    with pytest.raises(ValueError):
        layer.heat_from_trenches(column())


def test_connect_manual(param) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(modes=4), wire=False)
    assert layer.grounds == []
    assert len(layer.contacts) == 4

    pads = [(8.0, 2.0), (7.0, 2.0), (7.0, 13.0), (8.0, 13.0)]
    for port, pad in zip(layer.ports, pads):
        layer.add_pad(pad)
        contact = layer.connect(port, pad, start_dir='W')
        assert isinstance(contact, Polygon)
    layer.check()
    assert len(layer.contacts) == 4


@pytest.mark.parametrize('stop', [(5.0, 1.0), (1.0, 5.0), (5.0, 5.0), (4.013, 2.777), (5.0, 1.004)])
def test_shortest_path(param, stop) -> None:
    path = PatchLayer(**param)._shortest_path((1.0, 1.0), stop, 0.045, [])
    assert path.coords[0] == pytest.approx((1.0, 1.0))
    assert path.coords[-1] == pytest.approx(stop)

    # Just horizontal, vertical and diagonal segments
    dx, dy = np.abs(np.diff(np.array(path.coords), axis=0)).T
    assert np.all((dx < 1e-9) | (dy < 1e-9) | (np.abs(dx - dy) < 1e-9))

    # Length of the shortest octilinear path
    a, b = sorted((abs(stop[0] - 1.0), abs(stop[1] - 1.0)))
    assert path.length == pytest.approx(b - a + np.sqrt(2) * a, abs=0.05)


def test_connect_raise(param) -> None:
    layer = PatchLayer(**param)
    with pytest.raises(ValueError):
        layer.connect((1, 1), (2, 2), start_dir='UP')
    layer.add_obstacle(box(4, 0, 5, 15))
    with pytest.raises(ValueError, match='No path found'):
        layer.connect((1, 1), (10, 1))


def test_add_patch(param) -> None:
    layer = PatchLayer(**param)
    layer.add_patch(box(1, 1, 2, 2))
    layer.add_patch(box(3, 1, 4, 2), layer='ground')
    layer.add_patch(box(5, 1, 6, 2), layer='heater')
    assert len(layer.contacts) == len(layer.grounds) == len(layer.heaters) == 1
    layer.check()
    with pytest.raises(ValueError):
        layer.add_patch(box(1, 1, 2, 2), layer='metal')
    with pytest.raises(ValueError):
        layer.add_patch(Polygon())


@pytest.mark.parametrize(
    'shape, msg',
    [
        (box(2.010, 1, 3, 2), 'apart'),
        (box(9.9, 7.0, 10.1, 8.0), 'trench'),
        (box(19, 1, 21, 2), 'outside'),
    ],
)
def test_check_raise(param, shape, msg) -> None:
    layer = PatchLayer(**param)
    layer.heat_from_trenches(column(), wire=False)
    layer.add_patch(box(1, 1, 2, 2))
    layer.check()
    layer.add_patch(shape)
    with pytest.raises(ValueError, match=msg):
        layer.check()


def test_corner_marks(param, pl) -> None:
    assert len(pl.marks) == 2
    xmin = min(t.bounds[0] for t in pl._trenches)
    assert all(m.bounds[0] == pytest.approx(xmin) for m in pl.marks)
    layer = PatchLayer(**param, corner_marks=False)
    layer.heat_from_trenches(column())
    assert layer.marks == []


# PatchWriter
def test_writer_init(gc_param, pl) -> None:
    assert PatchWriter(gc_param).objs == []
    assert PatchWriter(gc_param, objects=pl).objs == [pl]
    wr = PatchWriter(gc_param, objects=[pl])
    assert wr.objs == [pl]
    assert wr.fab_time == 0.0


def test_writer_add(gc_param, pl) -> None:
    wr = PatchWriter(gc_param)
    wr.add(pl)
    wr.add([pl, pl])
    assert len(wr.objs) == 3
    with pytest.raises(TypeError):
        wr.add(Marker())


def test_writer_plot(gc_param, pl) -> None:
    wr = PatchWriter(gc_param, objects=pl)
    shapes = {'Heater': pl.heaters, 'Contact': pl.contacts + pl.marks, 'Ground': pl.grounds}
    for plot in (wr.plot2d, wr.plot3d):
        fig = plot()
        # One trace for each type of patch, with the shapes separated by NaN values
        for name, polygons in shapes.items():
            (trace,) = (t for t in fig.data if t.name == name)
            assert np.isnan(trace.x).sum() == len(polygons) - 1
            assert np.nanmin(trace.x) == pytest.approx(min(p.bounds[0] for p in polygons), abs=1e-3)
            assert np.nanmax(trace.y) == pytest.approx(max(p.bounds[3] for p in polygons), abs=1e-3)
        num = len(fig.data)
        assert plot(fig=fig) is fig
        assert len(fig.data) == num + len(shapes)


def test_writer_pgm(gc_param, pl, tmp_path) -> None:
    PatchWriter(gc_param, objects=pl).pgm()
    assert not list(tmp_path.iterdir())


def test_writer_gds_empty(gc_param, tmp_path) -> None:
    assert GDSWriter(gc_param).gds() is None
    assert not list(tmp_path.iterdir())


def test_gds_content(gc_param, pl) -> None:
    fn = GDSWriter(gc_param, objects=[pl, column()]).gds()
    assert fn.name == 'testCell.gds'
    lib = gdstk.read_gds(fn)
    assert lib.unit == pytest.approx(1e-6)
    assert lib.precision == pytest.approx(1e-9)
    (cell,) = lib.top_level()
    cell.flatten()

    def area(layer: int) -> float:
        return sum(p.area() for p in cell.polygons if p.layer == layer) * 1e-6

    assert area(1) == pytest.approx(sum(p.area for p in pl.heaters + pl.marks), rel=1e-4)
    assert area(2) == pytest.approx(sum(p.area for p in pl.contacts + pl.grounds + pl.marks), rel=1e-4)
    assert area(10) == pytest.approx(sum(p.area for p in pl._trenches), rel=1e-3)
    assert area(99) == pytest.approx(SAMPLE[0] * SAMPLE[1])
    assert max(len(p.points) for p in cell.polygons) <= 200


def test_gds_holes(gc_param) -> None:
    layer = PatchLayer(samplesize=SAMPLE)
    ring = box(1, 1, 3, 3).difference(box(1.5, 1.5, 2.5, 2.5))
    layer.add_patch(ring)
    fn = GDSWriter(gc_param, objects=layer).gds('ring')
    cell = gdstk.read_gds(fn).top_level()[0].flatten()
    polygons = [p for p in cell.polygons if p.layer == 2]
    assert sum(p.area() for p in polygons) == pytest.approx(ring.area * 1e6)
    assert not any(p.contain((2000, 2000)) for p in polygons)


def test_gds_bottom_view(gc_param) -> None:
    layer = PatchLayer(samplesize=SAMPLE)
    layer.add_patch(box(1, 1, 2, 2))
    fn = GDSWriter(gc_param, objects=layer).gds(view='bottom')
    (patch,) = (p for p in gdstk.read_gds(fn).top_level()[0].flatten().polygons if p.layer == 2)
    height = SAMPLE[1] * 1e3
    assert np.allclose(patch.bounding_box(), ((1000, height - 2000), (2000, height - 1000)))


def test_gds_overlap_raise(gc_param, pl) -> None:
    other = PatchLayer(samplesize=SAMPLE)
    other.add_patch(pl.contacts[0])
    with pytest.raises(ValueError, match='overlap'):
        GDSWriter(gc_param, objects=[pl, other]).gds()


# Device
def test_device_gds(gc_param, pl, tmp_path) -> None:
    mk = Marker()
    mk.alignment([1.0, 1.0])
    wg = Waveguide(samplesize=SAMPLE)
    wg.start([-2, 7.5, 0.035]).linear([24, 0, 0]).end()

    dev = Device(**gc_param)
    dev.add([column(), wg], layer='layer1')
    dev.add([pl, mk], layer='layer2')
    dev.gds('masks')

    (cell,) = gdstk.read_gds(tmp_path / 'masks.gds').top_level()
    assert [ref.cell.name for ref in cell.references] == ['layer1', 'layer2']
    cell.flatten()
    layers = [p.layer for p in cell.polygons]
    assert layers.count(1) == len(pl.heaters + pl.marks) + 4
    assert layers.count(2) == len(pl.contacts + pl.grounds + pl.marks) + 4
    assert layers.count(10) == 9
    assert layers.count(11) == 1
    assert layers.count(12) == 2
    # Waveguide is cut at the edges of the sample
    (guide,) = (p for p in cell.polygons if p.layer == 11)
    assert guide.bounding_box()[0][0] == pytest.approx(0.0)
    assert guide.bounding_box()[1][0] == pytest.approx(SAMPLE[0] * 1e3)


def test_device_gds_active_layers(gc_param, pl, tmp_path) -> None:
    dev = Device(**gc_param)
    dev.add(column(), layer='trenches')
    dev.add(pl, layer='heaters')
    dev.off('trenches')
    dev.gds()
    (cell,) = gdstk.read_gds(tmp_path / 'testCell.gds').top_level()
    assert {p.layer for p in cell.flatten().polygons} == {1, 2, 99}


def test_gds_custom_layers(gc_param) -> None:
    fn = GDSWriter(gc_param, objects=column(), layers={'trench': (42, 1)}).gds()
    cell = gdstk.read_gds(fn).top_level()[0].flatten()
    assert {(p.layer, p.datatype) for p in cell.polygons} == {(42, 1), (99, 0)}
    assert GDSWriter.layers['trench'] == (10, 0)


def test_gds_cell_names(gc_param) -> None:
    wr = GDSWriter(gc_param)
    wr.add(column(), cell='testCell')
    wr.add(column(), cell='my-layer')
    wr.add(column(), cell='my layer')
    names = [cell.name for cell in gdstk.read_gds(wr.gds()).cells]
    assert len(set(names)) == 4


def test_gds_wrong_object(gc_param) -> None:
    with pytest.raises(TypeError):
        GDSWriter(gc_param, objects=[1])


def test_device_export_load(gc_param, pl, tmp_path) -> None:
    dev = Device(**gc_param)
    dev.add(pl)
    dev.export()
    dev2 = Device.load_objects(Path(tmp_path) / 'EXPORT' / 'BASE', gc_param, level=1)
    objs = [o for c in dev2.layers.values() for o in c.objects[PatchLayer]]
    assert objs == [pl]
