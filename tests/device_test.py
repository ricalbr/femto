from __future__ import annotations

import os
import pathlib
from contextlib import nullcontext as does_not_raise
from pathlib import Path

import numpy as np
import openpyxl
import pytest
from femto.curves import sin
from femto.device import Cell
from femto.device import Device
from femto.device import Layer
from femto.helpers import delete_folder
from femto.helpers import flatten
from femto.marker import Marker
from femto.patch import PatchLayer
from femto.trench import Trench
from femto.trench import TrenchColumn
from femto.waveguide import NasuWaveguide
from femto.waveguide import Waveguide
from shapely.geometry import Polygon


@pytest.fixture
def ss_param() -> dict:
    return dict(
        book_name='custom_book_name.xlsx',
        sheet_name='custom_sheet_name',
        columns_names=['name', 'power', 'speed', 'scan', 'depth', 'int_dist', 'yin', 'yout', 'obs'],
    )


@pytest.fixture
def gc_param() -> dict:
    p = dict(
        filename='testCell.pgm',
        laser='PHAROS',
        shift_origin=(0.5, 0.5),
        samplesize=(25, 1),
    )
    return p


@pytest.fixture
def list_wg() -> list[Waveguide]:
    PARAM_WG = dict(speed=20, radius=25, pitch=0.080, int_dist=0.007, samplesize=(25, 3))

    coup = [Waveguide(**PARAM_WG) for _ in range(5)]
    for i, wg in enumerate(coup):
        wg.start([-2, i * wg.pitch, 0.035])
        wg.linear([5, 0, 0])
        wg.coupler(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
        wg.coupler(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
        wg.linear([5, 0, 0])
        wg.end()
    return coup


@pytest.fixture
def list_mk() -> list[Marker]:
    PARAM_MK = dict(scan=1, speed=2, speed_pos=5, speed_closed=5, depth=0.000, lx=1, ly=1)
    markers = []
    for x, y in zip(range(4, 8), range(3, 7)):
        m = Marker(**PARAM_MK)
        m.cross([x, y])
        markers.append(m)
    return markers


@pytest.fixture
def list_tcol(list_wg) -> list[TrenchColumn]:
    PARAM_TC = dict(
        length=1.0,
        base_folder='',
        y_min=-0.1,
        y_max=4 * 0.08 + 0.1,
        u=[30.339, 32.825],
    )
    x_c = [3, 7.5, 10.5]
    t_col = []
    for x in x_c:
        T = TrenchColumn(x_center=x, **PARAM_TC)
        T.dig_from_waveguide(flatten([list_wg]))
        t_col.append(T)
    return t_col


@pytest.fixture
def device(gc_param) -> Device:
    return Device(**gc_param)


@pytest.fixture
def cell() -> Layer:
    return Layer()


# Cell
def test_cell_init(cell) -> None:
    assert cell.name == 'base'
    assert cell.description is None
    assert isinstance(cell._objs, dict)
    assert cell._objs == {
        PatchLayer: [],
        TrenchColumn: [],
        Marker: [],
        Waveguide: [],
        NasuWaveguide: [],
    }


@pytest.mark.parametrize(
    'name, exp',
    [
        ('base', 'base'),
        ('base test', 'base-test'),
        ('TEST-TEST', 'test-test'),
        ('test_test', 'test_test'),
        ('A B C', 'a-b-c'),
        ('ab C', 'ab-c'),
        ('ab C  ', 'ab-c'),
        ('ab C     ', 'ab-c'),
        ('ab C     d', 'ab-c-----d'),
    ],
)
def test_cell_rename(name, exp) -> None:
    cell = Layer(name=name)
    assert cell.name == exp


@pytest.mark.parametrize(
    'name, exp',
    [
        ('base', 'base'),
        ('base test', 'base-test'),
        ('TEST-TEST', 'test-test'),
        ('test_test', 'test_test'),
        ('A B C', 'a-b-c'),
        ('ab C', 'ab-c'),
    ],
)
def test_cell_repr(name, exp) -> None:
    cell = Layer(name=name)
    assert cell.__repr__() == f'Layer {exp}'


def test_cell_objects_empty(cell) -> None:
    assert isinstance(cell.objects, dict)
    assert cell.objects == {
        PatchLayer: [],
        TrenchColumn: [],
        Marker: [],
        Waveguide: [],
        NasuWaveguide: [],
    }


def test_cell_objects(cell, list_wg, list_mk) -> None:
    cell.add(list_wg)
    cell.add(list_mk)
    cell.add([list_wg, list_mk])
    obj = cell.objects
    assert obj[TrenchColumn] == []
    assert obj[NasuWaveguide] == []
    assert obj[Waveguide] == flatten([list_wg, list_wg])
    assert obj[Marker] == flatten([list_mk, list_mk])


@pytest.mark.parametrize(
    'inp, expectation',
    [
        ([Waveguide(), Waveguide()], does_not_raise()),
        ([Marker(), [Waveguide(), Waveguide()]], does_not_raise()),
        ([Trench(Polygon()), Waveguide()], pytest.raises(TypeError)),
        ([], does_not_raise()),
    ],
)
def test_cell_parse_objects_raise(cell, inp, expectation) -> None:
    with expectation:
        cell.add(inp)


def test_cell_add(list_wg, list_mk, list_tcol) -> None:
    cell = Layer()
    cell.add(list_wg)
    assert cell.objects[Waveguide] == list_wg
    assert cell.objects[TrenchColumn] == []
    assert cell.objects[Marker] == []
    assert cell.objects[TrenchColumn] == []
    assert cell.objects[NasuWaveguide] == []
    del cell

    cell = Layer()
    cell.add(list_wg)
    assert cell.objects[Waveguide] == list_wg
    assert cell.objects[TrenchColumn] == []
    assert cell.objects[Marker] == []
    assert cell.objects[NasuWaveguide] == []

    cell.add(list_mk)
    assert cell.objects[Waveguide] == list_wg
    assert cell.objects[TrenchColumn] == []
    assert cell.objects[Marker] == list_mk
    assert cell.objects[NasuWaveguide] == []

    cell.add(list_tcol)
    assert cell.objects[Waveguide] == list_wg
    assert cell.objects[TrenchColumn] == list_tcol
    assert cell.objects[Marker] == list_mk
    assert cell.objects[NasuWaveguide] == []
    del cell

    cell = Layer()
    cell.add(list_wg)
    cell.add(list_mk)
    cell.add(list_tcol)
    assert cell.objects[Waveguide] == list_wg
    assert cell.objects[TrenchColumn] == list_tcol
    assert cell.objects[Marker] == list_mk
    assert cell.objects[NasuWaveguide] == []
    del cell

    cell = Layer()
    cell.add(list_wg)
    cell.add(list_mk)
    cell.add(list_wg)
    cell.add(list_tcol)
    cell.add(list_tcol)
    cell.add(list_wg)
    assert cell.objects[Waveguide] == list_wg * 3
    assert cell.objects[TrenchColumn] == list_tcol * 2
    assert cell.objects[Marker] == list_mk
    assert cell.objects[NasuWaveguide] == []
    del cell


@pytest.mark.parametrize(
    'inp, expectation',
    [
        ([Waveguide(), Waveguide()], does_not_raise()),
        ([Marker(), [Waveguide(), Waveguide()]], does_not_raise()),
        ([Trench(Polygon()), Waveguide()], pytest.raises(TypeError)),
        ([], does_not_raise()),
        ([1, 2, Waveguide(), Marker], pytest.raises(TypeError)),
    ],
)
def test_cell_ass_raise(cell, inp, expectation) -> None:
    with expectation:
        cell.add(inp)


# Device
def test_device_init(device, gc_param) -> None:
    assert device.layers == {}
    assert device.fig is None
    assert device.fabrication_time == 0.0

    assert device._param == gc_param


def test_device_from_dict(device, gc_param) -> None:
    dev = Device.from_dict(gc_param)
    assert dev.layers == device.layers
    assert dev._param == device._param
    assert dev._param == gc_param
    assert dev.fig is device.fig
    assert dev.fabrication_time == dev.fabrication_time


def test_device_from_dict_w_kwargs(device, gc_param) -> None:
    dev = Device.from_dict(gc_param, filename='test_kwargs', flip_x=True)

    param = device._param
    param.update({'filename': 'test_kwargs', 'flip_x': True})

    assert dev.layers == device.layers
    assert dev._param == param
    assert dev.fig is device.fig
    assert dev.fabrication_time == dev.fabrication_time


def test_device_keys(device) -> None:
    c1 = Layer(name='name1')
    c2 = Layer(name='name2')
    c3 = Layer(name='name3')
    c4 = Layer(name='name4')

    device.add([c1, c2, c3, c4])
    assert device.keys == ['name1', 'name2', 'name3', 'name4']


def test_device_remove_cell(device, cell) -> None:
    c2 = Layer(name='c2')
    c3 = Layer(name='c3')
    device.add(cell)
    device.add(c2)
    device.add(c3)

    device.remove(c2.name)
    assert 'c2' not in device.layers.keys()

    device.remove(c3.name)
    assert 'c3' not in device.layers.keys()

    device.remove(cell.name)
    assert cell.name not in device.layers.keys()
    assert list(device.layers.keys()) == []


def test_device_remove_cell_not_present(device, cell) -> None:
    c2 = Layer(name='c2')
    c3 = Layer(name='c3')
    device.add(c2)
    device.add(c3)

    with pytest.raises(KeyError):
        device.remove(cell.name)


def test_device_add_cell_same_name(device, cell) -> None:
    c2 = cell
    with pytest.raises(KeyError):
        device.add(cell)
        device.add(c2)


def test_device_add_cell(device, cell, list_tcol, list_wg) -> None:
    c2 = Layer(name='new')
    c2.add(list_wg)
    device.add(list_tcol)

    device.add(c2)
    assert len(device.layers.values()) == 2
    assert all(keys in ['base', 'new'] for keys in device.layers.keys())

    assert device.layers['base'].objects[Waveguide] == []
    assert device.layers['base'].objects[NasuWaveguide] == []
    assert device.layers['base'].objects[Marker] == []
    assert device.layers['base'].objects[TrenchColumn] == list_tcol

    assert device.layers['new'].objects[Waveguide] == list_wg
    assert device.layers['new'].objects[NasuWaveguide] == []
    assert device.layers['new'].objects[Marker] == []
    assert device.layers['new'].objects[TrenchColumn] == []


def test_device_add_to_cell(device, cell, list_wg, list_mk) -> None:
    c2 = Layer(name='new')
    c2.add(list_wg)
    device.add(c2)

    assert device.layers['new'].objects[Waveguide] == list_wg
    assert device.layers['new'].objects[NasuWaveguide] == []
    assert device.layers['new'].objects[Marker] == []
    assert device.layers['new'].objects[TrenchColumn] == []

    device.add(list_mk, layer=c2.name)
    assert len(device.layers.values()) == 1
    assert list(device.layers.keys()) == ['new']

    assert device.layers['new'].objects[Waveguide] == list_wg
    assert device.layers['new'].objects[NasuWaveguide] == []
    assert device.layers['new'].objects[Marker] == list_mk
    assert device.layers['new'].objects[TrenchColumn] == []


def test_device_add_to_non_existing_cell(device, cell, list_wg, list_mk) -> None:
    c2 = Layer(name='new')
    c2.add(list_wg)
    device.add(c2)

    assert device.layers['new'].objects[Waveguide] == list_wg
    assert device.layers['new'].objects[NasuWaveguide] == []
    assert device.layers['new'].objects[Marker] == []
    assert device.layers['new'].objects[TrenchColumn] == []

    device.add(list_mk, layer='new2')
    assert len(device.layers.values()) == 2
    assert list(device.layers.keys()) == ['new', 'new2']

    assert device.layers['new2'].objects[Waveguide] == []
    assert device.layers['new2'].objects[NasuWaveguide] == []
    assert device.layers['new2'].objects[Marker] == list_mk
    assert device.layers['new2'].objects[TrenchColumn] == []


def test_device_add_list_femtobjs(device, list_wg, list_mk, list_tcol) -> None:
    listone = flatten([list_wg, list_mk, list_tcol])
    device.add(listone)

    assert device.layers['base'].objects[Waveguide] == list_wg
    assert device.layers['base'].objects[NasuWaveguide] == []
    assert device.layers['base'].objects[Marker] == list_mk
    assert device.layers['base'].objects[TrenchColumn] == list_tcol


def test_device_add_list_femtobjs_multi(device, list_wg, list_mk, list_tcol) -> None:
    listone = flatten([list_wg, list_mk, list_tcol, list_wg, list_wg])
    device.add(listone)

    assert device.layers['base'].objects[Waveguide] == list_wg * 3
    assert device.layers['base'].objects[NasuWaveguide] == []
    assert device.layers['base'].objects[Marker] == list_mk
    assert device.layers['base'].objects[TrenchColumn] == list_tcol


def test_device_add_single_femtobjs(device, list_wg, list_mk, list_tcol) -> None:
    wg, mk, tc = list_wg[0], list_mk[0], list_tcol[0]
    device.add(wg)
    device.add(mk)
    device.add(tc)

    assert device.layers['base'].objects[Waveguide] == [wg]
    assert device.layers['base'].objects[NasuWaveguide] == []
    assert device.layers['base'].objects[Marker] == [mk]
    assert device.layers['base'].objects[TrenchColumn] == [tc]


def test_device_add_single_cell(device) -> None:
    cell = Layer(name='test')
    device.add(cell)

    assert len(device.layers.values()) == 1
    assert list(device.layers.keys()) == ['test']
    assert device.layers['test'].objects[Waveguide] == []
    assert device.layers['test'].objects[NasuWaveguide] == []
    assert device.layers['test'].objects[Marker] == []
    assert device.layers['test'].objects[TrenchColumn] == []


def test_device_add_single_cell_multi(device) -> None:
    cell = Layer(name='test')
    device.add(cell)
    cell = Layer(name='test1')
    device.add(cell)
    cell = Layer(name='test2')
    device.add(cell)

    assert len(device.layers.values()) == 3
    assert list(device.layers.keys()) == ['test', 'test1', 'test2']
    assert device.layers['test'].objects[Waveguide] == []
    assert device.layers['test'].objects[NasuWaveguide] == []
    assert device.layers['test'].objects[Marker] == []
    assert device.layers['test'].objects[TrenchColumn] == []

    assert device.layers['test1'].objects[Waveguide] == []
    assert device.layers['test1'].objects[NasuWaveguide] == []
    assert device.layers['test1'].objects[Marker] == []
    assert device.layers['test1'].objects[TrenchColumn] == []

    assert device.layers['test2'].objects[Waveguide] == []
    assert device.layers['test2'].objects[NasuWaveguide] == []
    assert device.layers['test2'].objects[Marker] == []
    assert device.layers['test2'].objects[TrenchColumn] == []


def test_device_add_list_cell_multi(device) -> None:
    cell1 = Layer(name='test')
    cell2 = Layer(name='test1')
    cell3 = Layer(name='test2')
    device.add([cell1, cell2, cell3])

    assert len(device.layers.values()) == 3
    assert list(device.layers.keys()) == ['test', 'test1', 'test2']
    assert device.layers['test'].objects[Waveguide] == []
    assert device.layers['test'].objects[NasuWaveguide] == []
    assert device.layers['test'].objects[Marker] == []
    assert device.layers['test'].objects[TrenchColumn] == []

    assert device.layers['test1'].objects[Waveguide] == []
    assert device.layers['test1'].objects[NasuWaveguide] == []
    assert device.layers['test1'].objects[Marker] == []
    assert device.layers['test1'].objects[TrenchColumn] == []

    assert device.layers['test2'].objects[Waveguide] == []
    assert device.layers['test2'].objects[NasuWaveguide] == []
    assert device.layers['test2'].objects[Marker] == []
    assert device.layers['test2'].objects[TrenchColumn] == []


@pytest.mark.parametrize(
    'elem, exp',
    [
        ([Waveguide(), 1, 2, 3], pytest.raises(TypeError)),
        ([Waveguide(), Marker(), Marker()], does_not_raise()),
        ([[[Waveguide(), Marker(), Marker()]]], does_not_raise()),
        (NasuWaveguide(), does_not_raise()),
        ([NasuWaveguide(), Waveguide()], does_not_raise()),
        ([Waveguide()], does_not_raise()),
        ([None], pytest.raises(TypeError)),
        (None, pytest.raises(TypeError)),
    ],
)
def test_device_add_raise(device, elem, exp) -> None:
    with exp:
        device.add(elem)


def test_plot2d_save(device, list_wg, list_mk, list_tcol) -> None:
    device.add([list_wg, list_mk, list_tcol])

    device.plot2d(save=False, show=False)
    assert not (Path('.').cwd() / 'scheme.html').is_file()
    assert device.fig is not None


def test_plot2d_save_true(device, list_wg, list_mk, list_tcol) -> None:
    device.add([list_wg, list_mk, list_tcol])

    device.plot2d(show=False, save=True)
    assert (Path('.').cwd() / 'scheme.html').is_file()
    assert device.fig is not None
    (Path('.').cwd() / 'scheme.html').unlink()


def test_plot3d_save(device, list_wg, list_mk, list_tcol) -> None:
    device.add([list_wg, list_mk, list_tcol])

    device.plot3d(save=False, show=False)
    assert not (Path('.').cwd() / 'scheme.html').is_file()
    assert device.fig is not None


def test_plot3d_save_true(device, list_wg, list_mk, list_tcol) -> None:
    device.add([list_wg, list_mk, list_tcol])

    device.plot3d(show=False, save=True)
    assert (Path('.').cwd() / 'scheme.html').is_file()
    assert device.fig is not None
    (Path('.').cwd() / 'scheme.html').unlink()


def test_device_pgm(device, list_wg, list_mk) -> None:
    device.add([list_wg, list_mk])
    device.pgm()
    assert (Path().cwd() / 'testCell_WG.pgm').is_file()
    assert (Path().cwd() / 'testCell_MK.pgm').is_file()
    (Path().cwd() / 'testCell_WG.pgm').unlink()
    (Path().cwd() / 'testCell_MK.pgm').unlink()


def test_device_pgm_verbose(device, list_wg, list_mk) -> None:
    device.add([list_wg, list_mk])
    device.pgm(verbose=True)
    assert (Path().cwd() / 'testCell_WG.pgm').is_file()
    assert (Path().cwd() / 'testCell_MK.pgm').is_file()
    (Path().cwd() / 'testCell_WG.pgm').unlink()
    (Path().cwd() / 'testCell_MK.pgm').unlink()


def test_device_pgm_custom_folder(device, list_wg, list_mk) -> None:
    cell = Layer(name='test')
    cell.add([list_wg, list_mk])
    device.add(cell)
    device.pgm()
    assert (Path().cwd() / 'TEST_WG.pgm').is_file()
    assert (Path().cwd() / 'TEST_MK.pgm').is_file()
    (Path().cwd() / 'TEST_WG.pgm').unlink()
    (Path().cwd() / 'TEST_MK.pgm').unlink()


def test_device_pgm_custom_folder_and_base(device, list_wg, list_mk) -> None:
    cell = Layer(name='test')
    cell.add([list_wg, list_mk])
    device.add(cell)
    device.add([list_wg, list_mk])
    device.pgm()

    assert (Path().cwd() / 'TEST_WG.pgm').is_file()
    assert (Path().cwd() / 'TEST_MK.pgm').is_file()
    (Path().cwd() / 'TEST_WG.pgm').unlink()
    (Path().cwd() / 'TEST_MK.pgm').unlink()

    assert (Path().cwd() / 'BASE_WG.pgm').is_file()
    assert (Path().cwd() / 'BASE_MK.pgm').is_file()
    (Path().cwd() / 'BASE_WG.pgm').unlink()
    (Path().cwd() / 'BASE_MK.pgm').unlink()


def test_device_xlsx(device, list_wg, list_mk, ss_param) -> None:
    device.add([list_wg, list_mk])
    device.xlsx(**ss_param)
    assert (Path().cwd() / 'custom_book_name.xlsx').is_file()
    (Path().cwd() / 'custom_book_name.xlsx').unlink()


def test_device_xlsx_meta(device, list_wg, list_mk, ss_param) -> None:
    device.add([list_wg, list_mk])
    ss_param['metadata'] = {'laser': 'UWE'}
    device.xlsx(**ss_param)
    assert (Path().cwd() / 'custom_book_name.xlsx').is_file()
    wb = openpyxl.load_workbook(Path().cwd() / 'custom_book_name.xlsx')
    assert wb['custom_sheet_name'].cell(row=25, column=3).value == 'UWE'
    (Path().cwd() / 'custom_book_name.xlsx').unlink()


def test_device_xlsx_meta_ext(device, list_wg, list_mk, ss_param) -> None:
    device.add([list_wg, list_mk])
    ss_param['metadata'] = {'laser': 'UWE'}
    device.xlsx(**ss_param)
    assert (Path().cwd() / 'custom_book_name.xlsx').is_file()
    wb = openpyxl.load_workbook(Path().cwd() / 'custom_book_name.xlsx')
    assert wb['custom_sheet_name'].cell(row=25, column=3).value == 'UWE'
    (Path().cwd() / 'custom_book_name.xlsx').unlink()


def test_device_save_empty(device) -> None:
    assert device.save() is None
    assert not (Path('.').cwd() / 'scheme.html').is_file()


@pytest.mark.parametrize(
    'fn, expected',
    [
        ('test.html', 'test.html'),
        ('TEST.HTML', 'TEST.html'),
        ('test', 'test.html'),
        ('test.svg', 'test.svg'),
        ('test.pdf', 'test.pdf'),
        ('test.jpeg', 'test.jpeg'),
        ('test.png', 'test.png'),
    ],
)
def test_device_save(device, fn, expected) -> None:
    device.plot2d(show=False)
    opt = {'width': 480, 'height': 320, 'scale': 2}
    assert device.save(fn, opt) is None
    assert (Path('.').cwd() / expected).is_file()
    (Path('.').cwd() / expected).unlink()


def test_device_export(device, list_wg, list_mk) -> None:
    device.add([list_wg, list_mk])
    device.export()
    for i, _ in enumerate(list_wg):
        fn = Path().cwd() / 'EXPORT' / 'BASE' / f'WG_{i + 1:02}.pickle'
        assert fn.is_file()
    for i, _ in enumerate(list_mk):
        fn = Path().cwd() / 'EXPORT' / 'BASE' / f'MK_{i + 1:02}.pickle'
        assert fn.is_file()

    delete_folder(Path().cwd() / 'EXPORT')


def test_device_export_verbose(device, list_wg, list_mk) -> None:
    device.add([list_wg, list_mk])
    device.export()

    for i, _ in enumerate(list_wg):
        fn = Path().cwd() / 'EXPORT' / 'BASE' / f'WG_{i + 1:02}.pickle'
        assert fn.is_file()
    for i, _ in enumerate(list_mk):
        fn = Path().cwd() / 'EXPORT' / 'BASE' / f'MK_{i + 1:02}.pickle'
        assert fn.is_file()

    delete_folder(Path().cwd() / 'EXPORT')


def test_device_load_verbose(device, list_wg, list_mk, gc_param) -> None:
    device.add([list_wg, list_mk])
    device.export()

    fn = Path().cwd() / 'EXPORT' / 'BASE'

    d2 = Device.load_objects(fn, gc_param, verbose=True)
    assert d2.layers['base'].objects[Waveguide]
    assert d2.layers['base'].objects[Marker]
    assert not d2.layers['base'].objects[TrenchColumn]
    assert not d2.layers['base'].objects[NasuWaveguide]

    delete_folder(fn.parent)


def test_device_load_empty(list_wg, list_mk, list_tcol, gc_param) -> None:
    device = Device(**gc_param)
    device.add([list_tcol, list_wg, list_mk])
    device.export()

    # load on a different, empty path
    fn = Path().cwd() / 'EXPORT' / 'BAASE'

    fn.mkdir(parents=True, exist_ok=True)
    (fn / 'cell1').mkdir(parents=True, exist_ok=True)
    (fn / 'cell2').mkdir(parents=True, exist_ok=True)
    (fn / 'cell3').mkdir(parents=True, exist_ok=True)

    d2 = Device.load_objects(fn, gc_param, verbose=True)
    assert d2.layers == {}

    delete_folder(fn.parent)


def test_device_export_non_base_cell(device, list_wg, list_mk) -> None:
    cell = Layer(name='test')
    cell.add([list_wg, list_mk])
    device.add(cell)
    device.export()

    for i, _ in enumerate(list_wg):
        fn = Path().cwd() / 'EXPORT' / 'TEST' / f'WG_{i + 1:02}.pickle'
        assert fn.is_file()
    for i, _ in enumerate(list_mk):
        fn = Path().cwd() / 'EXPORT' / 'TEST' / f'MK_{i + 1:02}.pickle'
        assert fn.is_file()

    delete_folder(Path().cwd() / 'EXPORT')


def test_device_load_non_base_cell(device, gc_param, list_wg, list_mk, list_tcol) -> None:
    cell = Layer(name='test')
    cell.add([list_wg, list_mk, list_tcol])
    device.add(cell)
    device.export()
    del device

    fn = Path().cwd() / 'EXPORT' / 'TEST'

    d2 = Device.load_objects(fn, gc_param, verbose=True)
    assert d2.layers['test'].objects[Waveguide]
    assert d2.layers['test'].objects[Marker]
    assert d2.layers['test'].objects[TrenchColumn]
    assert not d2.layers['test'].objects[NasuWaveguide]
    # assert d2.writers[Waveguide].objs == list_wg
    # assert d2.writers[TrenchColumn].objs == list_tcol
    # assert d2.writers[Marker].objs == list_mk

    for root, dirs, files in os.walk(fn):
        for file in files:
            (pathlib.Path(root) / file).unlink()

    delete_folder(Path().cwd() / 'EXPORT')


# Layers
@pytest.fixture
def chip(gc_param, list_wg, list_mk, list_tcol, tmp_path) -> Device:
    dev = Device(**{**gc_param, 'export_dir': str(tmp_path)})
    dev.add(list_wg, layer='waveguides')
    dev.add(list_mk, layer='markers')
    dev.add(list_tcol, layer='trenches')
    return dev


def test_layer_iter(cell, list_wg, list_mk) -> None:
    assert len(cell) == 0
    cell.add([list_wg, list_mk])
    assert len(cell) == len(list_wg) + len(list_mk)
    assert sorted(map(id, cell)) == sorted(map(id, list_wg + list_mk))


def test_layer_add_invalid_adds_nothing(cell, list_wg) -> None:
    with pytest.raises(TypeError):
        cell.add([list_wg, 1])
    assert len(cell) == 0


def test_layer_add_subclass(cell) -> None:
    class CustomWaveguide(Waveguide):
        pass

    wg = CustomWaveguide()
    cell.add(wg)
    assert cell.objects[Waveguide] == [wg]


def test_device_toggle_layers(chip) -> None:
    def active() -> list[str]:
        return [layer.name for layer in chip.active_layers]

    assert active() == ['waveguides', 'markers', 'trenches']
    chip.off('markers')
    assert active() == ['waveguides', 'trenches']
    chip.toggle('markers', 'trenches')
    assert active() == ['waveguides', 'markers']
    chip.only('trenches')
    assert active() == ['trenches']
    chip.off()
    assert active() == []
    chip.on()
    assert active() == ['waveguides', 'markers', 'trenches']


@pytest.mark.parametrize('method', ['on', 'off', 'only', 'toggle', 'remove'])
def test_device_unknown_layer(chip, method) -> None:
    with pytest.raises(KeyError):
        getattr(chip, method)('unknown')
    assert len(chip.active_layers) == 3


def test_device_getitem(chip, list_wg) -> None:
    assert chip['WAVEGUIDES'].objects[Waveguide] == list_wg
    with pytest.raises(KeyError):
        chip['unknown']


def test_device_str(chip, list_mk) -> None:
    chip.off('markers')
    assert f'[off] markers: {len(list_mk)} Marker' in str(chip)


def test_device_same_layer_different_case(device, list_wg, list_mk) -> None:
    device.add(list_wg, layer='My Layer')
    device.add(list_mk, layer='my layer')
    assert device.keys == ['my-layer']


@pytest.mark.parametrize('method', ['plot2d', 'plot3d'])
def test_plot_hidden_layers(chip, method) -> None:
    chip.off('markers')
    getattr(chip, method)(show=False)
    groups = {}
    for trace in chip.fig.data:
        groups.setdefault(trace.legendgroup, []).append(trace)
    for name in chip.keys:
        traces = groups[f'layer-{name}']
        assert all((trace.visible == 'legendonly') == (name == 'markers') for trace in traces)
        # Each layer can be turned on and off from the legend
        assert any(trace.showlegend for trace in traces)


@pytest.mark.parametrize('method', ['plot2d', 'plot3d'])
@pytest.mark.parametrize('layer', [None, 'waveguides'])
def test_plot_shutter_button(device, method, layer) -> None:
    wg = Waveguide()
    wg.start([0, 0, 0.035]).linear([5, 0, 0]).end()
    device.add(wg, layer=layer)

    getattr(device, method)(show=False)
    closed = tuple(i for i, trace in enumerate(device.fig.data) if trace.name == 'Close Shutter')
    (button,) = (
        b for menu in device.fig.layout.updatemenus for b in menu.buttons if b.label.strip() == 'Close Shutter'
    )
    assert closed
    assert button.args == ({'mode': 'lines'}, closed)
    assert button.args2 == ({'mode': 'none'}, closed)
    assert not any(device.fig.data[i].showlegend for i in closed)

    getattr(device, method)(show=False, show_shutter_close=False)
    labels = [b.label.strip() for menu in device.fig.layout.updatemenus for b in menu.buttons]
    assert 'Close Shutter' not in labels


@pytest.mark.parametrize('method', ['plot2d', 'plot3d'])
def test_plot_shutter_path(device, method) -> None:
    wg = Waveguide()
    wg.start([0, 1, 0.035]).linear([5, 0, 0]).end()
    device.add(wg)
    getattr(device, method)(show=False)
    (opened,) = (t for t in device.fig.data if t.name == 'Waveguides')
    (closed,) = (t for t in device.fig.data if t.name == 'Close Shutter')
    x0 = device._param['shift_origin'][0]
    np.testing.assert_allclose(np.add(opened.x, x0), [0, 5], atol=1e-9)
    np.testing.assert_allclose(np.add(closed.x, x0), [0, np.nan, 5, 0], atol=1e-9)


@pytest.mark.parametrize('method', ['plot2d', 'plot3d'])
def test_plot_number_of_traces(device, list_wg, list_mk, list_tcol, method) -> None:
    # The number of traces does not depend on the number of objects
    device.add([list_wg, list_mk, list_tcol])
    getattr(device, method)(show=False)
    num = len(device.fig.data)
    device.add([list_wg, list_mk, list_tcol])
    getattr(device, method)(show=False)
    assert len(device.fig.data) == num


@pytest.mark.parametrize(
    'method, exp',
    [
        ('plot2d', ['Flip X', 'Flip Y', 'Equal Aspect Ratio', 'Close Shutter']),
        ('plot3d', ['3D View', 'Side View', 'Top View', 'Bottom View', 'Zoom To Circuit', 'Close Shutter']),
    ],
)
def test_plot_buttons(chip, method, exp) -> None:
    getattr(chip, method)(show=False)
    menus = chip.fig.layout.updatemenus
    assert [menu.buttons[0].label.strip() for menu in menus] == exp
    # Below the plot, with the same width and without overlaps
    assert {(menu.x, menu.y, menu.yanchor, len(menu.buttons[0].label)) for menu in menus} == {(1, 0, 'top', 20)}
    assert len({(menu.pad.r, menu.pad.t) for menu in menus}) == len(menus)


def test_plot_html_buttons(chip, tmp_path) -> None:
    chip.plot2d(show=False)
    chip.save(tmp_path / 'scheme.html')
    html = (tmp_path / 'scheme.html').read_text(encoding='utf-8')
    assert 'femto-buttons' in html
    assert "getElementById('{plot_id}')" not in html


@pytest.mark.parametrize('method', ['plot2d', 'plot3d'])
def test_plot_titles(device, list_wg, method) -> None:
    device.add(list_wg, layer='my waveguides')
    getattr(device, method)(show=False)
    title = next(t.legendgrouptitle.text for t in device.fig.data if t.name == 'Waveguides')
    assert title == '<b>My-Waveguides</b>'


def _screen_directions(camera) -> tuple[float, float]:
    """Directions of the `x` and `y` axes on the screen: positive if they point to the right and to the top."""
    eye = np.array([camera.eye.x, camera.eye.y, camera.eye.z])
    right = np.cross(-eye, [camera.up.x, camera.up.y, camera.up.z])
    return np.sign(right[0]), np.sign(np.cross(right, -eye)[1])


@pytest.mark.parametrize(
    'view, angle, x_dir, y_dir',
    [('top', 0, 1, 1), ('top', 180, -1, -1), ('bottom', 0, 1, -1), ('bottom', 180, -1, 1)],
)
def test_plot_view(chip, view, angle, x_dir, y_dir) -> None:
    chip.plot2d(show=False, view=view, angle=angle)
    assert (chip.fig.layout.xaxis.autorange == 'reversed') == (x_dir == -1)
    assert (chip.fig.layout.yaxis.autorange == 'reversed') == (y_dir == -1)

    # 3D plot has the same orientation, and the bottom facet is at z=0
    chip.plot3d(show=False, view=view, angle=angle)
    camera = chip.fig.layout.scene.camera
    assert _screen_directions(camera) == (x_dir, y_dir)
    assert (camera.eye.z > 0) == (view == 'top')


@pytest.mark.parametrize('kwargs', [{'view': 'left'}, {'angle': 45}])
def test_plot_view_raise(chip, kwargs) -> None:
    with pytest.raises(ValueError):
        chip.plot2d(show=False, **kwargs)
    with pytest.raises(ValueError):
        chip.plot3d(show=False, **kwargs)


def test_fabrication_files_active_layers(chip, tmp_path) -> None:
    chip.only('waveguides')
    chip.pgm()
    assert [f.name for f in tmp_path.rglob('*.pgm')] == ['WAVEGUIDES_WG.pgm']


def test_export_all_layers(chip, tmp_path) -> None:
    chip.off('markers')
    chip.export()
    assert {f.name for f in (tmp_path / 'EXPORT').iterdir()} == {'WAVEGUIDES', 'MARKERS', 'TRENCHES'}


def test_pgm_fabrication_time(chip) -> None:
    chip.pgm()
    total = chip.fabrication_time
    chip.pgm()
    assert chip.fabrication_time == pytest.approx(total)
    chip.off('trenches')
    chip.pgm()
    assert 0 < chip.fabrication_time < total


def test_load(gc_param, tmp_path, monkeypatch) -> None:
    gc_param = {**gc_param, 'export_dir': str(tmp_path)}
    wgs = []
    for i in range(12):
        wg = Waveguide()
        wg.start([0, i, 0.035]).linear([5, 0, 0]).end()
        wgs.append(wg)
    mk = Marker()
    mk.cross([1, 1])
    dev = Device(**gc_param)
    dev.add(wgs, layer='waveguides')
    dev.add(mk, layer='markers')
    dev.export()

    # All the layers, objects are in the same order
    dev = Device(**gc_param)
    dev.load(tmp_path / 'EXPORT')
    assert sorted(dev.keys) == ['markers', 'waveguides']
    assert [wg.path[1][0] for wg in dev['waveguides']] == list(range(12))

    # Single file, in a given layer
    dev.load(tmp_path / 'EXPORT' / 'WAVEGUIDES' / 'WG_03.pickle', layer='reference')
    assert [wg.path[1][0] for wg in dev['reference']] == [2]

    # Single layer, from the folder itself
    monkeypatch.chdir(tmp_path / 'EXPORT' / 'MARKERS')
    dev = Device(**gc_param)
    dev.load('.')
    assert dev.keys == ['markers']

    with pytest.raises(FileNotFoundError):
        dev.load('not-a-folder')


def test_old_interface(device, list_wg, list_mk) -> None:
    cell = Cell(name='cell1')
    cell.add(list_wg)
    device.add_cell(cell)
    device.add_to_cell(key='cell2', obj=list_mk)
    assert device.cells_collection is device.layers
    assert device.keys == ['cell1', 'cell2']
    device.remove_cell(cell)
    assert device.keys == ['cell2']
