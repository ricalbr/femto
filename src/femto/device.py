from __future__ import annotations

import copy
import pathlib
import re
from collections.abc import Iterator
from typing import Any
from typing import Union

import attrs
import dill
import plotly.graph_objects as go
from femto import logger
from femto.curves import sin
from femto.helpers import flatten
from femto.helpers import walklevel
from femto.marker import Marker
from femto.patch import PatchLayer
from femto.spreadsheet import Spreadsheet
from femto.trench import TrenchColumn
from femto.waveguide import NasuWaveguide
from femto.waveguide import Waveguide
from femto.writer import GDSWriter
from femto.writer import MarkerWriter
from femto.writer import NasuWriter
from femto.writer import PatchWriter
from femto.writer import plot2d_base_layer
from femto.writer import plot3d_base_layer
from femto.writer import TrenchWriter
from femto.writer import WaveguideWriter

femto_objects = Union[Waveguide, NasuWaveguide, Marker, TrenchColumn, PatchLayer]

# Writer used for each type of femto object
writers: dict[type[Any], type[Any]] = {
    PatchLayer: PatchWriter,
    TrenchColumn: TrenchWriter,
    Marker: MarkerWriter,
    Waveguide: WaveguideWriter,
    NasuWaveguide: NasuWriter,
}


@attrs.define(kw_only=True, repr=False)
class Layer:
    """Class representing a layer of a Device, a container for any kind of femto object.

    A layer can be turned on and off. When it is off, it is hidden in the plots and skipped in the fabrication files.
    """

    name: str = 'base'  #: Name of the layer. The default value is ``base``.
    description: str | None = None  #: Description of the content of the layer.
    active: bool = True  #: Flag, if False the layer is hidden in the plots and skipped in the fabrication files.

    _objs: dict[type[Any], list[Any]] = attrs.field(
        alias='_objs',
        factory=lambda: {typ: [] for typ in writers},
    )  #: Collection of femto objects in the layer.

    def __attrs_post_init__(self) -> None:
        self.name = self.name.strip().lower().replace(' ', '-')
        logger.debug(f'Init layer {self.name.upper()}.')

    def __repr__(self) -> str:
        return f'Layer {self.name}'

    def __str__(self) -> str:
        content = ', '.join(f'{len(objs)} {typ.__name__}' for typ, objs in self._objs.items() if objs)
        return f'[{"on" if self.active else "off":>3}] {self.name}: {content or "empty"}'

    def __iter__(self) -> Iterator[Any]:
        """Iterator over all the objects of the layer."""
        return iter([obj for objs in self._objs.values() for obj in objs])

    def __len__(self) -> int:
        return sum(len(objs) for objs in self._objs.values())

    def __bool__(self) -> bool:
        return True

    @property
    def objects(self) -> dict[type[Any], list[Any]]:
        """Objects of the layer.

        Returns
        -------
        dict[type[Any], list[Any]]
            Dictionary of the femto objects contained in the layer. The keys of the dictionary are the type of the
            objects and the values are the lists of objects.
        """
        return self._objs

    def add(self, objs: Any) -> None:
        """Add objects to the layer.

        Parameters
        ----------
        objs: femto_objects | list[femto_objects]
            Object, or (nested) list of objects, to add to the layer. If one of the objects is not valid nothing is
            added.

        Returns
        -------
        None.
        """
        sorted_objs = []
        for obj in flatten([objs]):
            typ = next((t for t in type(obj).__mro__ if t in writers), None)
            if typ is None:
                msg = f'Layers can only contain {[t.__name__ for t in writers]} objects. Given {type(obj).__name__}.'
                logger.error(msg)
                raise TypeError(msg)
            sorted_objs.append((typ, obj))
        for typ, obj in sorted_objs:
            self._objs[typ].append(obj)

    def toggle(self) -> None:
        """Turn the layer on if it is off, and vice versa."""
        self.active = not self.active


class Device:
    """Class representing a chip as a collection of layers."""

    def __init__(self, **param: Any | None) -> None:
        self.layers: dict[str, Layer] = {}
        self.fig: go.Figure | None = None
        self.fabrication_time: float = 0.0

        self._param: dict[str, Any] = copy.deepcopy(param)
        logger.info(f'Instantiate device {self._name.upper()}.')

    @classmethod
    def from_dict(cls, param: dict[str, Any], **kwargs: Any | None) -> Device:
        """Create an instance of the class from a dictionary.

        It takes a class and a dictionary, and returns an instance of the class with the dictionary's keys as the
        instance's attributes.

        Parameters
        ----------
        param: dict
           Dictionary mapping values to class attributes.
        kwargs: optional
           Series of keyword arguments that will be used to update the param file before the instantiation of the
           class.

        Returns
        -------
        Instance of class.
        """

        # Update parameters with kwargs
        p = copy.deepcopy(param)
        if kwargs:
            p.update(kwargs)

        logger.debug(f'Create {cls.__name__} object from dictionary.')
        return cls(**p)

    def __str__(self) -> str:
        return '\n'.join([f'Device {self._name}', *(f'  {layer}' for layer in self.layers.values())])

    def __getitem__(self, name: str) -> Layer:
        """Layer with a given name."""
        key = name.lower()
        if key not in self.layers:
            logger.error(f'Layer "{name}" not found, the layers are {self.keys}.')
            raise KeyError(f'Layer "{name}" not found, the layers are {self.keys}.')
        return self.layers[key]

    @property
    def _name(self) -> str:
        return str(self._param['filename']).rsplit('.', 1)[0]

    @property
    def keys(self) -> list[str]:
        """Names of the layers.

        Returns
        -------
        list[str]
            Return the list of the names of the layers added to current device.
        """
        return list(self.layers)

    @property
    def active_layers(self) -> list[Layer]:
        """Layers that are turned on.

        Returns
        -------
        list[Layer]
            List of the layers included in the fabrication files.
        """
        return [layer for layer in self.layers.values() if layer.active]

    # Layers
    def add(self, objs: Any, layer: str | None = None) -> None:
        """Add layers or objects to the device.

        Parameters
        ----------
        objs: Layer | femto_objects | list[Layer | femto_objects]
            Layer, object, or (nested) list of layers and objects.
        layer: str, optional
            Name of the layer where the objects are added. If the layer does not exist it is created. The default
            layer is ``base``.

        Returns
        -------
        None.

        Raises
        ------
        KeyError if a layer with the same name is already present.
        """
        elems = flatten([objs])
        for elem in elems:
            if isinstance(elem, Layer):
                if elem.name in self.layers:
                    logger.error(f'Layer "{elem.name}" already present, give another name.')
                    raise KeyError(f'Layer "{elem.name}" already present, give another name.')
                self.layers[elem.name] = elem

        items = [elem for elem in elems if not isinstance(elem, Layer)]
        if items or layer is not None:
            new = Layer(name=layer or 'base')
            target = self.layers.get(new.name, new)
            target.add(items)
            self.layers[target.name] = target

    def remove(self, name: str) -> Layer:
        """Remove a layer.

        Parameters
        ----------
        name: str
            Name of the layer.

        Returns
        -------
        Layer
            Layer removed from the device.
        """
        return self.layers.pop(self[name].name)

    def on(self, *names: str) -> None:
        """Turn on one or more layers.

        Parameters
        ----------
        names: str
            Names of the layers. If no name is given all the layers are turned on.

        Returns
        -------
        None.
        """
        self._set_active(names or self.keys, True)

    def off(self, *names: str) -> None:
        """Turn off one or more layers.

        They are hidden in the plots and skipped in the fabrication files (PGM, GDS and spreadsheet).

        Parameters
        ----------
        names: str
            Names of the layers. If no name is given all the layers are turned off.

        Returns
        -------
        None.
        """
        self._set_active(names or self.keys, False)

    def only(self, *names: str) -> None:
        """Turn on one or more layers and turn off all the others.

        Parameters
        ----------
        names: str
            Names of the layers.

        Returns
        -------
        None.
        """
        chosen = [self[name] for name in names]
        for layer in self.layers.values():
            layer.active = any(layer is c for c in chosen)

    def toggle(self, *names: str) -> None:
        """Change the state of one or more layers.

        Parameters
        ----------
        names: str
            Names of the layers.

        Returns
        -------
        None.
        """
        for layer in [self[name] for name in names]:
            layer.toggle()

    # Plot
    def plot2d(
        self,
        show: bool = True,
        save: bool = False,
        show_shutter_close: bool = True,
        view: str = 'top',
        angle: int = 0,
    ) -> None:
        """Plot 2D.

        2D plot of all the layers of the device. The layers that are off are hidden, they can be turned on by clicking
        on their name in the legend. The view does not modify the coordinates of the objects or the exported files.

        Parameters
        ----------
        show : bool, optional
            Boolean flag to automatically show the plot. The default value is True.
        save : bool, optional
            Boolean flag to automatically save the plot. The default value is False.
        show_shutter_close: bool, optional
            Boolean flag to automatically show the parts written with the shutter closed. The default value is True.
        view: str, optional
            Side of the chip to plot, either ``top`` or ``bottom``. The bottom view is the one obtained by turning the
            chip over around the `x` axis. The default value is ``top``.
        angle: int, optional
            Rotation of the view, either 0 or 180 degrees. The default value is 0.

        Returns
        -------
        None.
        """
        logger.info('Plotting 2D objects...')
        self._plot_layers('plot2d', show_shutter_close)
        x0, y0, x1, y1 = WaveguideWriter(self._param)._get_glass_borders()
        plot2d_base_layer(fig=self.fig, x0=x0, y0=y0, x1=x1, y1=y1, view=view, angle=angle)
        self._add_shutter_button(x=0.74)
        self._show_and_save(show, save)

    def plot3d(
        self,
        show: bool = True,
        save: bool = False,
        show_shutter_close: bool = True,
        view: str = 'top',
        angle: int = 0,
    ) -> None:
        """Plot 3D.

        3D plot of all the layers of the device. The layers that are off are hidden, they can be turned on by clicking
        on their name in the legend. The view does not modify the coordinates of the objects or the exported files.

        Parameters
        ----------
        show : bool, optional
            Boolean flag to automatically show the plot. The default value is True.
        save : bool, optional
            Boolean flag to automatically save the plot. The default value is False.
        show_shutter_close: bool, optional
            Boolean flag to automatically show the parts written with the shutter closed. The default value is True.
        view: str, optional
            Side of the chip to plot, either ``top`` or ``bottom``. The bottom view is the one obtained by turning the
            chip over around the `x` axis. The default value is ``top``.
        angle: int, optional
            Rotation of the view, either 0 or 180 degrees. The default value is 0.

        Returns
        -------
        None.
        """
        logger.info('Plotting 3D objects...')
        self._plot_layers('plot3d', show_shutter_close)
        plot3d_base_layer(self.fig, view=view, angle=angle)
        self._add_shutter_button(x=1.0)
        self._show_and_save(show, save)

    def save(self, filename: str = 'scheme.html', opt: dict[str, Any] | None = None) -> None:
        """Save figure.

        Save the plot as a file.

        Parameters
        ----------
        filename: str, optional
            Filename of the output image file. The default name is "scheme.html".
        opt : dict, optional
            Dictionary with exporting options specifications.

        Returns
        -------
        None

        See Also
        --------
        go.Figure.write_image : Method to export a plotly image.
        """

        if opt is None:
            opt = dict()
        default_opt = {'width': 1980, 'height': 1080, 'scale': 2}
        opt = {**default_opt, **opt}

        if self.fig is None:
            return None

        fn = pathlib.Path(filename)
        if fn.suffix.lower() in ['.html', '']:
            self.fig.write_html(str(fn.with_suffix('.html')))
        else:
            self.fig.write_image(str(fn), **opt)
        logger.info(f'Plot saved to "{fn}".')

    # Export
    def pgm(self, verbose: bool = False) -> None:
        """Produce PGM file.

        Create the PGM files for all the active layers of the device. The name of the files is the name of the layer.
        If the objects are just in the ``base`` layer, the filename of the device is used.

        Parameters
        ----------
        verbose : bool, optional
            Boolean flag to print informations during the export operation.

        Returns
        -------
        None.
        """
        self.fabrication_time = 0.0
        for layer in self._layers_to_export():
            logger.info(f'Generate G-Code of layer: {layer.name.upper()}.')
            filename = None if self.keys == ['base'] else layer.name.upper()
            for typ, objs in layer.objects.items():
                wr = writers[typ](self._param, objects=objs)
                wr.pgm(filename=filename, verbose=verbose)
                self.fabrication_time += wr.fab_time

    def gds(self, filename: str | None = None, view: str = 'top') -> None:
        """Produce GDS file.

        Create a single GDS file with all the active layers of the device. Each layer is a different cell of the file.

        Parameters
        ----------
        filename : str, optional
            Name of the GDS file. The default value is the filename of the device.
        view : str, optional
            Side of the chip, either ``top`` or ``bottom``. If ``bottom`` the design is mirrored, as it is seen when the
            chip is turned over around the `x` axis. The default value is ``top``.

        Returns
        -------
        None.

        See Also
        --------
        femto.writer.GDSWriter : class that converts femto objects to GDS polygons.
        """
        logger.info('Generate GDS file.')
        wr = GDSWriter(self._param)
        for layer in self._layers_to_export():
            wr.add(list(layer), cell=layer.name)
        wr.gds(filename=filename, view=view)

    def xlsx(self, metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Generate the spreadsheet.

        Add all the waveguides of the active layers to the spreadsheet.

        Parameters
        ----------
        metadata: dict[str, Any]
            Dictionary containing all of the metadata for the Spreadsheet file (e.g. fabrication info, etc.)

        Returns
        -------
        None.
        """

        # Case in which metadata is given as keyword argument, use it for the Spreadsheet generation
        if not metadata:
            meta = {
                'laser_name': self._param.get('laser') or '',
                'sample_name': pathlib.Path(self._param.get('filename') or '').stem,
            }
            metadata = {**self._param, **meta}

        # Fetch all the waveguides
        objs: list[Waveguide | NasuWaveguide] = []
        for layer in self._layers_to_export():
            objs.extend(layer.objects[Waveguide])
            objs.extend(layer.objects[NasuWaveguide])

        # Generate Spreadsheet
        logger.info('Generating spreadsheet...')
        export_dir = self._param.get('export_dir', '')
        with Spreadsheet(**kwargs, metadata=metadata, export_dir=export_dir) as S:
            S.write(objs)
        logger.info('Excel file created.')

    def export(self, export_dir: str = 'EXPORT') -> None:
        """Export objects as pickle files.

        Export all the objects as `pickle` files, also the ones in the layers that are off. The files are stored in a
        folder for each layer. The objects can be loaded again with the ``load`` method.

        Parameters
        ----------
        export_dir: str, optional
            Name of the directory inside which export objects.

        Returns
        -------
        None.
        """
        logger.info('Exporting layer objects...')
        for layer in self.layers.values():
            for typ, objs in layer.objects.items():
                wr = writers[typ](self._param, objects=objs)
                wr.export(filename=layer.name.upper(), export_root=export_dir)
        logger.info('Export completed.')

    # Load
    def load(self, path: str | pathlib.Path, layer: str | None = None, level: int = 1) -> None:
        """Load exported objects.

        The objects are added to the layers of the device. Each folder is loaded in a layer with the same name.

        Parameters
        ----------
        path: str | pathlib.Path
            Either the folder with all the exported layers, the folder of a single layer or a single file.
        layer: str, optional
            Name of the layer where all the objects are loaded. By default it is the name of the folder of each file.
        level: int, optional
            Depth level of the directory tree for loading files. The default value is 1, files are loaded from the
            given folder and its subfolders. ``level=0`` does not load any folder, ``level=-1`` traverse all of the
            subdirectories.

        Returns
        -------
        None.
        """
        path = pathlib.Path(path)
        if not path.exists():
            logger.error(f'No file or directory found in "{path}".')
            raise FileNotFoundError(f'No file or directory found in "{path}".')

        if path.is_file():
            files = [path]
        else:
            files = [pathlib.Path(root) / file for root, _, names in walklevel(path, level) for file in names]
            files = [file for file in files if file.suffix == '.pickle']
        if not files:
            logger.warning(f'No exported object is present in "{path}".')

        # Sort by number, so that the objects are loaded in the same order in which they were exported
        for file in sorted(files, key=lambda f: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', str(f))]):
            logger.debug(f'Loading {file} object...')
            with open(file, 'rb') as f:
                self.add(dill.load(f), layer=layer or file.resolve().parent.name)
        logger.info(f'Loaded {len(files)} objects.')

    # Private interface
    def _set_active(self, names: tuple[str, ...] | list[str], active: bool) -> None:
        for layer in [self[name] for name in names]:
            layer.active = active

    def _layers_to_export(self) -> list[Layer]:
        """Active layers, a message is printed for the other ones."""
        for layer in self.layers.values():
            if not layer.active:
                logger.info(f'Layer {layer.name.upper()} is off, skip it.')
        return self.active_layers

    def _plot_layers(self, method: str, show_shutter_close: bool) -> None:
        """Create a figure with all the layers. Traces are grouped such that the legend turns on and off the layers."""
        self.fig = go.Figure()
        for layer in self.layers.values():
            logger.debug(f'Plot of layer {layer.name.upper()}.')
            num_traces = len(self.fig.data)
            for typ, objs in layer.objects.items():
                if objs:
                    wr = writers[typ](self._param, objects=objs)
                    getattr(wr, method)(fig=self.fig, show_shutter_close=show_shutter_close)
            names = set()
            for trace in self.fig.data[num_traces:]:
                if self.keys != ['base']:
                    # One entry in the legend of each layer for each type of object
                    has_data = trace.x is not None and len(trace.x) > 0
                    trace.showlegend = has_data and trace.name not in names
                    trace.legendgroup = f'layer-{layer.name}'
                    trace.legendgrouptitle = dict(text=layer.name)
                    if has_data:
                        names.add(trace.name)
                if trace.name == 'Close Shutter':
                    # The closed path has its own button
                    trace.showlegend = False
                if not layer.active:
                    trace.visible = 'legendonly'

    def _add_shutter_button(self, x: float) -> None:
        """Add a button to show and hide the path with closed shutter of all the layers."""
        if self.fig is None:
            return
        closed = [i for i, trace in enumerate(self.fig.data) if trace.name == 'Close Shutter']
        if not closed:
            return
        # Change the mode and not the visibility of the traces, the latter depends on the state of the layers
        button = dict(
            label='Close Shutter',
            method='restyle',
            args=[{'mode': 'lines'}, closed],
            args2=[{'mode': 'none'}, closed],
        )
        menu = dict(
            type='buttons',
            showactive=True,
            active=0,
            x=x,
            xanchor='right',
            y=-0.18,
            yanchor='top',
            bgcolor='rgba(0,0,0,0)',
            borderwidth=0,
            pad=dict(t=0, r=0, l=0, b=0),
            buttons=[button],
        )
        self.fig.update_layout(updatemenus=[*self.fig.layout.updatemenus, menu])

    def _show_and_save(self, show: bool, save: bool) -> None:
        if show and self.fig is not None:
            logger.debug('Show plot.')
            self.fig.show()
        if save:
            self.save()

    # Old interface, based on cells instead of layers
    @property
    def cells_collection(self) -> dict[str, Layer]:
        """Old name of ``layers``."""
        return self.layers

    def add_cell(self, cell: Layer) -> None:
        """Old name of ``add``."""
        self.add(cell)

    def add_to_cell(self, key: str, obj: Any) -> None:
        """Old name of ``add``."""
        self.add(obj, layer=key)

    def remove_cell(self, cell: Layer) -> None:
        """Old name of ``remove``."""
        self.remove(cell.name)

    @classmethod
    def load_objects(
        cls, folder: str | pathlib.Path, param: dict[str, Any], level: int = 1, verbose: bool = False
    ) -> Device:
        """Create a device from exported objects, old interface of ``load``."""
        dev = cls(**param)
        dev.load(folder, level=level)
        return dev


Cell = Layer  #: Old name of the ``Layer`` class.


def main() -> None:
    """The main function of the script."""

    from femto.marker import Marker
    from femto.trench import TrenchColumn
    from femto.waveguide import Waveguide

    # Parameters
    param_wg: dict[str, Any] = dict(speed=20, radius=25, pitch=0.080, int_dist=0.007, samplesize=(25, 3))
    param_tc: dict[str, Any] = dict(length=1.0, base_folder='', y_min=0.9, y_max=4 * 0.080 + 1.1, u=[30.0, 32.0])
    param_gc: dict[str, Any] = dict(filename='testDevice.pgm', laser='PHAROS', samplesize=(25, 3))

    # Waveguides
    x_center = 0.0
    coup = [Waveguide(**param_wg) for _ in range(5)]
    for i, wg in enumerate(coup):
        wg.start([-2, i * wg.pitch + 1, 0.035])
        wg.linear([9, None, None], mode='INC')
        wg.coupler(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
        x_center = wg.lastx
        wg.coupler(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
        wg.end()

    # Marker
    mk = Marker(**param_wg)
    mk.text('dev_01', origin=[0.5, 0.5], height=0.25)

    # Trench
    tcol = TrenchColumn(x_center=x_center, **param_tc)
    tcol.dig_from_waveguide(coup, remove=[0, 1])

    # Layers
    chip = Device(**param_gc)
    chip.add(coup, layer='waveguides')
    chip.add(mk, layer='markers')
    chip.add(tcol, layer='trenches')

    # Hide the markers and look at the chip from the bottom
    chip.off('markers')
    print(chip)
    chip.plot2d(show=False, view='bottom')
    chip.save('scheme.html')

    # Fabrication files, just for trenches and waveguides
    chip.pgm()
    chip.gds()
    chip.xlsx()

    # Save the objects of all the layers
    chip.export()

    # Load the exported files
    copy_chip = Device(**param_gc)
    copy_chip.load('EXPORT')
    print(copy_chip)


if __name__ == '__main__':
    main()
