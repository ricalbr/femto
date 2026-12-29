from __future__ import annotations

import abc
import copy
import datetime
import itertools
import pathlib
from typing import Any

import dill
import gdstk
import numpy as np
import numpy.typing as npt
from femto import logger
from femto.helpers import flatten
from femto.helpers import listcast
from femto.helpers import split_mask
from femto.marker import Marker
from femto.patch import PatchLayer
from femto.pgmcompiler import PGMCompiler
from femto.trench import Trench
from femto.trench import TrenchColumn
from femto.waveguide import NasuWaveguide
from femto.waveguide import Waveguide
from plotly import graph_objs as go
from shapely import affinity
from shapely import geometry

nparray = npt.NDArray[np.float64]


def _check_view(view: str, angle: int = 0) -> None:
    """Check the parameters used to define the view of the chip."""
    if view not in ('top', 'bottom'):
        logger.error(f'The view must be either "top" or "bottom". Given {view}.')
        raise ValueError(f'The view must be either "top" or "bottom". Given {view}.')
    if angle not in (0, 180):
        logger.error(f'The angle must be either 0 or 180. Given {angle}.')
        raise ValueError(f'The angle must be either 0 or 180. Given {angle}.')


def plot2d_base_layer(
    fig: go.Figure, x0: float, y0: float, x1: float, y1: float, view: str = 'top', angle: int = 0
) -> go.Figure:
    """2D plot base layer.

    Helper function that updates a 2D plot by adding the rectangle representing the sample glass, the `(0, 0)`
    shift_origin point and formats the axes.

    Parameters
    ----------
    fig : go.Figure
        Plotly Figure object to update.
    x0 : float
        x-coordinate of the lower-left corner of the glass rectangle.
    y0 : float
        y-coordinate of the lower-left corner of the glass rectangle.
    x1 : float
        x-coordinate of the upper-right corner of the glass rectangle.
    y1 : float
        y-coordinate of the upper-right corner of the glass rectangle.
    view : str, optional
        Side of the chip, either ``top`` or ``bottom``. The default value is ``top``.
    angle : int, optional
        Rotation of the view, either 0 or 180 degrees. The default value is 0.

    Returns
    -------
    go.Figure
        Input figure updated with sample glass shape, shift_origin point and axes.
    """
    _check_view(view, angle)

    # GLASS
    logger.debug('Add glass shape.')
    fig.add_shape(
        type='rect',
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        fillcolor='#E0F2F1',
        line_color='#000000',
        line_width=2,
        layer='below',
        name='Glass',
        legendgroup='glass',
        showlegend=True,
    )

    # ORIGIN
    logger.debug('Add origin reference.')
    fig.add_trace(
        go.Scattergl(
            x=[0],
            y=[0],
            marker=dict(color='red', size=12),
            hoverinfo='none',
            showlegend=True,
            name='Origin',
            legendgroup='origin',
        )
    )

    logger.debug('Add axis labels.')
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(pad=15),
        xaxis=dict(
            title='x [mm]',
            showgrid=False,
            zeroline=False,
            showline=True,
            linewidth=1,
            linecolor='black',
            ticklen=10,
            tick0=0,
            ticks='outside',
            fixedrange=False,
            minor=dict(
                ticklen=5,
                tickmode='linear',
                ticks='outside',
            ),
        ),
        yaxis=dict(
            title='y [mm]',
            showgrid=False,
            zeroline=False,
            showline=True,
            linewidth=1,
            linecolor='black',
            ticklen=10,
            tick0=0,
            ticks='outside',
            fixedrange=False,
            minor=dict(
                ticklen=5,
                tickmode='linear',
                ticks='outside',
            ),
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=[-0.2],
            y=[-0.1],
            mode='text',
            text=['(0,0)'],
            textposition='bottom left',
            legendgroup='origin',
            name='Origin',
            showlegend=False,
            hoverinfo='skip',
            textfont=dict(color='red'),
        )
    )

    # Set the view by reversing the axes, in this way the coordinates of the objects do not change
    logger.debug(f'Set {view} view, rotated by {angle} degrees.')
    buttons = [
        dict(
            label='Equal Aspect Ratio',
            method='relayout',
            args=[{'yaxis.scaleanchor': 'x', 'yaxis.scaleratio': 1}],
            args2=[{'yaxis.scaleanchor': None}],
        )
    ]
    for axis, reverse in (('xaxis', angle == 180), ('yaxis', (view == 'bottom') != (angle == 180))):
        fig.update_layout({axis: dict(autorange='reversed' if reverse else True)})
        # The range must be cleared, otherwise a reversed axis stays reversed
        args = [[{f'{axis}.range': None, f'{axis}.autorange': value}] for value in ('reversed', True)]
        flip, restore = reversed(args) if reverse else args
        buttons.append(dict(label=f'Flip {axis[0]}', method='relayout', args=flip, args2=restore))

    fig.update_layout(
        margin=dict(b=110),
        legend=dict(
            groupclick='togglegroup',
            orientation='h',
            x=0.0,
            xanchor='left',
            y=-0.18,
            yanchor='top',
            # entrywidthmode="fraction",
            # entrywidth=0.12,
        ),
        # A menu for each button, so that they are independent from each other
        updatemenus=[
            dict(
                type='buttons',
                showactive=True,
                active=-1,
                x=x,
                xanchor='right',
                y=-0.18,
                yanchor='top',
                bgcolor='rgba(0,0,0,0)',
                borderwidth=0,
                pad=dict(t=0, r=0, l=0, b=0),
                buttons=[button],
            )
            for x, button in zip((1.0, 0.86, 0.80), buttons)
        ],
    )

    return fig


def plot3d_base_layer(fig: go.Figure, view: str = 'top', angle: int = 0) -> go.Figure:
    """3D plot base layer.

    Helper function that updates a 3D plot by adding the sample glass, the `(0, 0, 0)` shift_origin point and formats
    the axes.

    Parameters
    ----------
    fig : go.Figure
        Plotly Figure object to update.
    view : str, optional
        Side of the chip, either ``top`` or ``bottom``. The default value is ``top``.
    angle : int, optional
        Rotation of the view, either 0 or 180 degrees. The default value is 0.

    Returns
    -------
    go.Figure
        Input figure updated with sample glass shape, shift_origin point and axes.
    """
    _check_view(view, angle)

    # ORIGIN
    logger.debug('Add origin reference.')
    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            marker=dict(color='red', size=12),
            hoverinfo='none',
            showlegend=True,
            name='Origin',
            legendgroup='origin',
        )
    )

    logger.debug('Add axis labels and fix camera angle.')
    # The bottom facet of the chip is at z=0. Views have the same orientation of the ones of the 2D plot
    side = 1 if view == 'top' else -1
    up = side if angle == 0 else -side
    fig.update_layout(
        scene_camera=dict(up=dict(x=0, y=up * np.cos(45), z=np.sin(45)), eye=dict(x=0.0, y=0.0, z=2.5 * side)),
        scene=dict(
            bgcolor='rgba(0,0,0,0)',
            aspectratio=dict(
                x=2,
                y=1,
                z=0.25,
            ),
            xaxis=dict(
                title='x [mm]',
                showgrid=False,
                zeroline=False,
            ),
            yaxis=dict(
                title='y [mm]',
                showgrid=False,
                zeroline=False,
            ),
            zaxis=dict(
                title='z [mm]',
                showgrid=False,
                zeroline=False,
            ),
        ),
    )
    fig.add_trace(
        go.Scatter3d(
            x=[-0.2],
            y=[-0.1],
            z=[-0.1],
            mode='text',
            text=['(0,0,0)'],
            textposition='bottom left',
            legendgroup='origin',
            name='Origin',
            showlegend=False,
            hoverinfo='skip',
            textfont=dict(color='red'),
        )
    )

    fig.update_layout(
        margin=dict(b=110),
        legend=dict(
            groupclick='togglegroup',
            orientation='h',
            x=0.0,
            xanchor='left',
            y=-0.18,
            yanchor='top',
            # entrywidthmode="fraction",
            # entrywidth=0.12,
        ),
    )
    return fig


def first_legend(fig, group):
    return not any(trace.legendgroup == group for trace in fig.data)


class Writer(PGMCompiler, abc.ABC):
    """Abstract class representing a G-Code Writer object.

    A Writer class is a super-object that can store homogeneous objects (Waveguides, Markers, Trenches,
    etc.) and provides methods to append objects, plot, and export them as .pgm files.
    """

    __slots__ = ()

    def compute_movement_time(self, points: nparray) -> float:
        """Compute total movement time for given points using the same transformations as PGMCompiler.write().

        This method delegates to PGMCompiler.compute_movement_time() which applies the same geometrical
        transformations (shift_origin, warp compensation, flip, rotation, refractive index scaling)
        before computing the path length and movement time.

        Parameters
        ----------
        points: numpy.ndarray
            Numpy matrix containing the values of the tuple [X,Y,Z,F,S] coordinates.
            Shape should be (5, N) where rows are X, Y, Z, F, S.

        Returns
        -------
        float
            Total movement time in seconds (including dwell time from shutter transitions).
        """
        return super().compute_movement_time(points)

    @property
    @abc.abstractmethod
    def objs(self) -> list[Any]:
        """Objects.

        Abstract property for returning the objects contained inside a given Writer.

        Returns
        -------
        list
           List of objects contained in the current Writer.
        """

    @property
    @abc.abstractmethod
    def fab_time(self) -> float:
        """Fabrication time.

        Abstract property for returning the total fabrication time for objects in a given Writer.

        Returns
        -------
        float
           Total fabrication time [s].
        """

    @abc.abstractmethod
    def add(self, objs: Any) -> None:
        """Add objects.

        Abstract method for adding objects to a Writer.

        Parameters
        ----------
        obj : Any
            Object to be added to current Writer.

        Returns
        -------
        None
        """

    @abc.abstractmethod
    def plot2d(
        self,
        fig: go.Figure | None = None,
        show_shutter_close: bool = True,
        style: dict[str, Any] | None = None,
    ) -> go.Figure:
        """Plot 2D.

        Abstract method for plotting the object stored in Writer's object list.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the object
            stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored objects.

        See Also
        --------
        go.Figure : Plotly figure object.
        """

    @abc.abstractmethod
    def plot3d(
        self,
        fig: go.Figure | None = None,
        show_shutter_close: bool = True,
        style: dict[str, Any] | None = None,
    ) -> go.Figure:
        """Plot 3D.

        Abstract method for plotting the object stored in Writer's object list.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the object
            stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored objects.

        See Also
        --------
        go.Figure : Plotly figure object.
        """

    @abc.abstractmethod
    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Abstract method for exporting the objects stored in Writer object as PGM file.

        Parameters
        ----------
        filename: str, optional
            Name of the .pgm file. The default value is ``self.filename``.
        verbose : bool, optional
            Boolean flag, if ``True`` some information about the exporting procedures are printed. The default value is
            ``False``.

        Returns
        -------
        None

        See Also
        --------
        ``femto.pgmcompiler.PGMCompiler`` : class that convert lists of points to PGM file.
        """

    def _get_glass_borders(self) -> tuple[float, float, float, float]:
        return (
            self.shift_origin[0] if self.flip_x else 0 - self.shift_origin[0],
            self.shift_origin[1] if self.flip_y else 0 - self.shift_origin[1],
            self.shift_origin[0] - self.xsample if self.flip_x else self.xsample - self.shift_origin[0],
            self.shift_origin[1] - self.ysample if self.flip_y else self.ysample - self.shift_origin[1],
        )

    def export(
        self, filename: str | pathlib.Path | None = None, export_root: str | pathlib.Path | None = 'EXPORT'
    ) -> None:
        """Export objects.

        The export the list of objects into a pickle file.

        filename: str | pathlib.Path, optional
            Optional name of the final directory into which export objects, useful to export various Cell objects
            with different filenames in the same ``export_path`` folder. The default value is the ``filename``
            attribute of the Writer object.

        export_root: str | pathlib.Path, optional
            Name of the directory inside which export objects. The objects are exported in an ``EXPORT`` directory by
            default. If the export path is ``None``, the export path will be the current working directory.

        Returns
        -------
        None
        """

        filepath = (
            self.CWD / (self.export_dir or '') / (export_root or '') / pathlib.Path(filename or self.filename).stem
        )
        filepath.mkdir(exist_ok=True, parents=True)

        for i, el in enumerate(self.objs):
            objpath = filepath / f'{el.id}_{i + 1:02}.pickle'
            with open(objpath, 'wb') as f:
                dill.dump(el, f)


class TrenchWriter(Writer):
    """Trench Writer class."""

    __slots__ = ('dirname', '_obj_list', '_trenches', '_beds', '_param', '_export_path', '_fabtime')

    def __init__(
        self,
        param: dict[str, Any],
        objects: TrenchColumn | list[TrenchColumn] | None = None,
        dirname: str = 'TRENCH',
        **kwargs: Any | None,
    ) -> None:
        p = copy.deepcopy(param)
        p.update(kwargs)

        super().__init__(**p)
        self.dirname: str = dirname

        self._obj_list: list[TrenchColumn] = [] if objects is None else flatten(listcast(objects))
        self._trenches: list[Trench] = [tr for col in self._obj_list for tr in col]
        self._beds: list[Trench] = [ubed for col in self._obj_list for ubed in col.bed_list]

        self._param: dict[str, Any] = p
        self._export_path = self.CWD / (self.export_dir or '') / (self.dirname or '')
        self._fabtime: float = 0.0

    @property
    def objs(self) -> list[TrenchColumn]:
        """TrenchColumn objects.

        Returns the TrenchColumn objects contained inside a TrenchWriter.

        Returns
        -------
        list
           List of TrenchColumn objects.
        """
        return self._obj_list

    @property
    def trench_list(self) -> list[Trench]:
        """Trench objects.

        Returns the list of Trench objects contained inside a TrenchWriter.

        Returns
        -------
        list
           List of Trench objects.
        """
        return self._trenches

    @property
    def beds_list(self) -> list[Trench]:
        """Bed objects.

        Returns the list of bed objects contained inside a TrenchWriter.

        Returns
        -------
        list
           List of bed objects.
        """
        return self._beds

    @property
    def fab_time(self) -> float:
        """Trench fabrication time.

        Returns
        -------
        float
           Total trench fabrication time [s].
        """
        logger.debug(f'Return fabrication time = {self._fabtime}.')
        return self._fabtime

    def add(self, objs: TrenchColumn) -> None:
        """Append TrenchColumn objects.

        Parameters
        ----------
        objs: TrenchColumn
            TrenchColumn object to be added to object list.

        Returns
        -------
        None.
        """

        objs_cast = flatten([objs])
        for obj in objs_cast:
            if not isinstance(obj, TrenchColumn):
                logger.error(f'The object must be a TrenchColumn. {type(obj).__name__} was given.')
                raise TypeError(f'The object must be a TrenchColumn. {type(obj).__name__} was given.')
            self._obj_list.append(obj)
            self._trenches.extend(obj.trench_list)
            logger.debug('Append U-Trench to _obj_list.')
            self._beds.extend(obj.bed_list)
            logger.debug('Append Trench bed to _trenchbed.')

    def plot2d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 2D.

        2D plot of the Trench objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Trench
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored Trench.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot2d_trench(fig=fig, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot2d_trench(fig=fig, style=style)
        x0, y0, x1, y1 = self._get_glass_borders()
        fig = plot2d_base_layer(fig, x0=x0, y0=y0, x1=x1, y1=y1)  # Add glass, shift_origin and axis elements
        return fig

    def plot3d(
        self,
        fig: go.Figure | None = None,
        show_shutter_close: bool = True,
        style: dict[str, Any] | None = None,
    ) -> go.Figure:
        """Plot 3D.

        3D plot of the Trench objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Trench
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored Trench.
        """
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot3d_trench(fig=fig, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot3d_trench(fig=fig, style=style)
        fig = plot3d_base_layer(fig)  # Add glass, shift_origin and axis elements
        return fig

    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Function for the compilation of TrenchColumn objects.
        For each trench in the column, the function first compile a PGM file for border (or wall) and for the floor
        inside a directory given by the user (``self.base_folder``).
        Secondly, the function produce a `FARCALL.pgm` program to fabricate all the trenches in the column.

        Parameters
        ----------
        filename: str, optional
            Name of the .pgm file. The default value is ``self.filename``.
        verbose : bool, optional
            Boolean flag, if ``True`` some information about the exporting procedures are printed. The default value is
            ``False``.

        Returns
        -------
        None.

        See Also
        --------
        ``femto.pgmcompiler.PGMCompiler`` : class that convert lists of points to PGM file.
        """

        if not self._obj_list:
            logger.debug('No object in current writer, no PGM file created.')
            return None

        if filename is not None:
            self._export_path = self._export_path / filename.upper()

        # Export each Trench for each TrenchColumn
        _tc_fab_time = 0.0
        for i_col, col in enumerate(self._obj_list):
            # Prepare PGM files export directory
            col_dir = self._export_path / col.base_folder / f'trenchCol{i_col + 1:03}'
            col_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f'Export trench column to "{col_dir}".')

            # Export walls and floors as .pgm files (now returns fabrication time)
            _tc_fab_time += self._export_trench_column(column=col, column_path=col_dir)

            # Create FARCALL.pgm file for all trenches in current column
            _tc_fab_time += self._farcall_trench_column(column=col, index=i_col, verbose=verbose)
            verbose = False  # set verbose to False for all the next files.

        if len(self._obj_list) > 1:
            # Create a MAIN farcall file, calls all columns .pgm scripts
            logger.debug('Generate MAIN.pgm file.')
            farcall_list = [str(pathlib.Path(f'FARCALL{i + 1:03}.pgm')) for i, _ in enumerate(self._obj_list)]
            # Use the last column's base_folder for the MAIN file
            last_col = self._obj_list[-1]
            fn = self._export_path / last_col.base_folder / 'MAIN.pgm'
            with PGMCompiler.from_dict(
                self._param, filename=fn, aerotech_angle=None, rotation_angle=None, verbose=False
            ) as G:
                G.farcall_list(farcall_list)
                _tc_fab_time += G.total_dwell_time

        self._fabtime = _tc_fab_time
        string = '{:.<49} {}'.format(
            'Estimated isolation trenches fabrication time: ', datetime.timedelta(seconds=int(self._fabtime))
        )
        logger.info(string)

    def export_array2d(
        self,
        filename: pathlib.Path,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        speed: float | list[float],
        forced_deceleration: bool | list[bool] | npt.NDArray[np.bool_] = False,
    ) -> float:
        """Export 2D path to PGM file.

        Helper function that produces a series of movements at given traslation speed and without shuttering
        operations for a 2D point matrix.
        The function parse the points input points, applies the rotation and homothety transformations and parse all
        the ``LINEAR`` instructions.

        Parameters
        ----------
        filename : pathlib.Path
            Filename of the output `PGM` file.
        x : numpy.ndarray
            `x` coordinates array [mm].
        y : numpy.ndarray
            `y` coordinates array [mm].
        speed : float | list[float]
            Translation speed [mm/s].
        forced_deceleration: bool
            Add a `G9` command before `LINEAR` movements to reduce the acceleration to zero after the motion is
            completed.

        Returns
        -------
        float
            Estimated fabrication time for this path [s].

        See Also
        --------
        pgmcompiler.transform_points : series of geometrical transformation on input points.
        pathlib.Path : class representing cross-system filepaths.
        """

        # Transform points (for compute_movement_time, z=0)
        x_arr, y_arr, _ = self.transform_points(x, y, np.zeros_like(x))
        z_arr_time = np.zeros_like(x_arr)

        # Build points array for compute_movement_time: [X, Y, Z, F, S]
        # All shutter open (S=1) since this is "without shuttering operations"
        speed_arr = np.array(listcast(speed))
        if speed_arr.size == 1:
            speed_arr = np.full_like(x_arr, speed_arr[0])
        s_arr = np.ones_like(x_arr)

        points = np.vstack([x_arr, y_arr, z_arr_time, speed_arr, s_arr])

        # Compute movement time using the same transformations as write()
        fab_time = self.compute_movement_time(points)

        # For G-code export, z is None (2D path)
        z_arr_export = [None]

        # Export points
        instr = [
            self._format_args(x, y, z, f)
            for (x, y, z, f) in itertools.zip_longest(x_arr, y_arr, z_arr_export, listcast(speed))
        ]

        gcode_instr = []
        for line, dec in itertools.zip_longest(instr, listcast(forced_deceleration)):
            if bool(dec):
                gcode_instr.append(f'G9 G1 {line}\n')
            else:
                gcode_instr.append(f'G1 {line}\n')

        logger.debug('Export 2D path.')
        with open(filename, 'w') as file:
            file.write(''.join(gcode_instr))

        return fab_time

    # Private interface
    def _export_trench_column(self, column: TrenchColumn, column_path: pathlib.Path) -> float:
        """Export Trench columns to PGM file.

        Helper function that exports the wall and floor scripts for each trench in a Trench Column.

        Parameters
        ----------
        column : TrenchColumn
            TrenchColumn object containing the Trench blocks to export.
        column_path : pathlib.Path
            Directory for the floor and wall `PGM` files.

        Returns
        -------
        float
            Total fabrication time for the exported trench column [s].

        See Also
        --------
        pathlib.Path : class representing cross-system filepaths.
        """

        total_fab_time = 0.0

        for i, trench in enumerate(column):
            # Wall script
            x_wall, y_wall = trench.border
            logger.debug(f'Export trench wall (border) for trench {trench}.')
            total_fab_time += self.export_array2d(
                filename=column_path / f'trench{i + 1:03}_WALL.pgm',
                x=x_wall,
                y=y_wall,
                speed=column.speed_wall,
            )

            # Floor script
            x_floor = np.array([])
            y_floor = np.array([])
            f_decel = np.array([])

            for idx, (x_temp, y_temp) in enumerate(trench.toolpath()):
                if idx >= trench.num_insets:
                    f_temp = np.ones_like(x_temp, dtype=bool)
                else:
                    f_temp = np.empty_like(x_temp, dtype=object)
                    f_temp[0], f_temp[-1] = True, True

                x_floor = np.append(x_floor, x_temp)
                y_floor = np.append(y_floor, y_temp)
                f_decel = np.append(f_decel, f_temp)

            logger.debug(f'Export trench floor for trench {trench}.')
            total_fab_time += self.export_array2d(
                filename=column_path / f'trench{i + 1:03}_FLOOR.pgm',
                x=x_floor,
                y=y_floor,
                speed=column.speed_floor,
                forced_deceleration=f_decel,
            )

        # Bed script
        for i, bed_block in enumerate(column.bed_list):
            logger.debug(f'Export trench bed for {bed_block}.')

            x_bed_block = np.array([])
            y_bed_block = np.array([])
            f_decel = np.array([])

            for idx, (x_temp, y_temp) in enumerate(bed_block.toolpath()):
                if idx == bed_block.num_insets:
                    f_temp = np.ones_like(x_temp, dtype=bool)
                else:
                    f_temp = np.empty_like(x_temp, dtype=object)
                    f_temp[0], f_temp[-1] = True, True

                x_bed_block = np.append(x_bed_block, x_temp)
                y_bed_block = np.append(y_bed_block, y_temp)
                f_decel = np.append(f_decel, f_temp)

            total_fab_time += self.export_array2d(
                filename=column_path / f'trench_BED_{i + 1:03}.pgm',
                x=x_bed_block,
                y=y_bed_block,
                speed=column.speed_floor,
                forced_deceleration=f_decel,
            )

        return total_fab_time

    def _farcall_trench_column(self, column: TrenchColumn, index: int, verbose: bool = False) -> float:
        """Trench Column FARCALL generator

        The function compiles a Trench Column by loading the wall and floor scripts, and then calling them with the
        appropriate order and `U` parameters.
        It produces a `FARCALL` file calling all the trenches of the TrenchColumn.

        Parameters
        ----------
        column: TrenchColumn
            TrenchColumn object to fabricate (and export as `PGM` file).
        index: int
            Index of the trench column. It is used for automatic filename creation.

        Returns
        -------
        float
            Total fabrication time for the farcall program [s].
        """

        logger.debug('Generate U-Trench columns FARCALL.pgm file.')
        column_param = dict(self._param.copy())
        column_param['filename'] = self._export_path / column.base_folder / f'FARCALL{index + 1:03}.pgm'
        with PGMCompiler.from_dict(column_param, verbose=verbose) as G:
            G.dvar(['ZCURR'])

            for nbox, (i_trc, trench) in list(itertools.product(range(column.nboxz), list(enumerate(column)))):
                # load filenames (wall/floor)
                wall_filename = f'trench{i_trc + 1:03}_WALL.pgm'
                floor_filename = f'trench{i_trc + 1:03}_FLOOR.pgm'
                wall_path = pathlib.Path(f'trenchCol{index + 1:03}') / wall_filename
                floor_path = pathlib.Path(f'trenchCol{index + 1:03}') / floor_filename

                # INIT POINT
                x0, y0, z0 = self.transform_points(
                    trench.xborder[0],
                    trench.yborder[0],
                    np.array(nbox * column.h_box + column.z_off),
                )
                G.comment(f'+--- COLUMN #{index + 1}, TRENCH #{i_trc + 1} LEVEL {nbox + 1} ---+')

                # WALL
                G.load_program(str(wall_path))
                G.instruction(f'MSGDISPLAY 1, "COL {index + 1:03}, TR {i_trc + 1:03}, LV {nbox + 1:03}, W"\n')
                G.shutter(state='OFF')
                if column.u:
                    G.instruction(f'G1 U{column.u[0]:.6f}')
                    G.dwell(self.long_pause)
                G.move_to([float(x0), float(y0), float(z0)], speed_pos=column.speed_closed)

                G.instruction(f'$ZCURR = {float(z0):.6f}')
                G.shutter(state='ON')
                with G.repeat(column.n_repeat):
                    G.farcall(wall_filename)
                    G.instruction(f'$ZCURR = $ZCURR + {column.deltaz / super().neff:.6f}')
                    G.instruction('G1 Z$ZCURR')
                G.remove_program(wall_filename)

                # FLOOR
                G.shutter(state='OFF')
                G.load_program(str(floor_path))
                G.instruction(f'MSGDISPLAY 1, "COL {index + 1:03}, TR {i_trc + 1:03}, LV {nbox + 1:03}, F"\n')
                if column.u:
                    G.instruction(f'G1 U{column.u[-1]:.6f}')
                    G.dwell(self.long_pause)
                G.shutter(state='ON')
                G.farcall(floor_filename)
                G.shutter(state='OFF')
                if column.u:
                    G.instruction(f'G1 U{column.u[0]:.6f}')
                G.remove_program(floor_filename)

            # BED - use last nbox value or 0 if no trenches
            nbox_val = nbox if 'nbox' in locals() else 0
            for i_bed, bed_block in enumerate(column.bed_list):
                x0, y0, z0 = self.transform_points(
                    np.array(bed_block.block.exterior.coords.xy[0])[0],
                    np.array(bed_block.block.exterior.coords.xy[1])[0],
                    np.array(nbox_val * column.h_box + column.z_off),
                )
                # load filenames (beds)
                bed_filename = f'trench_BED_{i_bed + 1:03}.pgm'
                bed_path = pathlib.Path(f'trenchCol{index + 1:03}') / bed_filename

                G.comment(f'+--- COLUMN #{index + 1}, TRENCH BED #{i_bed + 1} ---+')

                G.shutter(state='OFF')
                G.load_program(str(bed_path))
                G.instruction(f'MSGDISPLAY 1, "COL {index + 1:03}, BED {i_bed + 1:03}"\n')
                if column.u:
                    G.instruction(f'G1 U{column.u[-1]:.6f}')
                    G.dwell(self.long_pause)
                G.move_to([float(x0), float(y0), None], speed_pos=column.speed_closed)
                G.shutter(state='ON')
                G.farcall(bed_filename)
                G.shutter(state='OFF')
                if column.u:
                    G.instruction(f'G1 U{column.u[0]:.6f}')
                G.remove_program(bed_filename)

            G.instruction('MSGCLEAR -1\n')
            return G.total_dwell_time

    def _plot2d_trench(self, fig: go.Figure, style: dict[str, Any] | None = None) -> go.Figure:
        """2D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for each ``Trench``
        stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the trench traces.
        style : dict
            Dictionary containing all the styling parameters of the trench traces.

        Returns
        -------
        go.Figure
            Input figure with added trench traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scattergl : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_utcargs = {'fillcolor': '#BEBEBE', 'mode': 'none', 'hoverinfo': 'none'}
        utcargs = {**default_utcargs, **style}
        default_tcargs = {'fillcolor': '#7E7E7E', 'mode': 'none', 'hoverinfo': 'none'}
        tcargs = {**default_tcargs, **style}

        logger.debug('Add trenches beds shapes to figure.')
        first = first_legend(fig, 'tc')
        for bd in self._beds:
            xt, yt = bd.border
            xt, yt, *_ = self.transform_points(xt, yt, np.zeros_like(xt, dtype=np.float64))

            fig.add_trace(
                go.Scattergl(
                    x=xt,
                    y=yt,
                    fill='toself',
                    **utcargs,
                    hovertemplate='(%{x:.4f}, %{y:.4f})<extra>TR</extra>',
                    showlegend=first,
                    name='Trench',
                    legendgroup='tc',
                )
            )
            first = False

        logger.debug('Add trenches shapes to figure.')
        for tr in self._trenches:
            # get points and transform them
            xt, yt = tr.border
            xt, yt, *_ = self.transform_points(xt, yt, np.zeros_like(xt, dtype=np.float64))

            fig.add_trace(
                go.Scattergl(
                    x=xt,
                    y=yt,
                    fill='toself',
                    **tcargs,
                    hovertemplate='(%{x:.4f}, %{y:.4f})<extra>TR</extra>',
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                )
            )
        return fig

    def _plot3d_trench(self, fig: go.Figure, style: dict[str, Any] | None = None) -> go.Figure:
        if style is None:
            style = dict()
        default_utcargs = {'dash': 'solid', 'color': '#000000', 'width': 1.5}
        utcargs = {**default_utcargs, **style}

        if not self._trenches:
            return fig

        first = first_legend(fig, 'tc')
        for tr in self._trenches:
            # get points and transform them
            xt, yt = tr.border
            xt, yt, *_ = self.transform_points(xt, yt, np.zeros_like(xt, dtype=np.float64))

            # Wall surface
            x = np.array([xt, xt])
            y = np.array([yt, yt])
            z = np.array([np.zeros_like(xt), tr.height * np.ones_like(xt)])
            fig.add_trace(
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    colorscale=[[0, 'grey'], [1, 'grey']],
                    showlegend=first,
                    name='Trench',
                    legendgroup='tc',
                    hoverinfo='skip',
                    showscale=False,
                    opacity=0.6,
                )
            )
            first = False

            # Floor surface
            if len(xt) % 2:
                xt = np.append(xt, xt[0])
                yt = np.append(yt, yt[0])

            n = len(xt) // 2
            v = np.linspace(0, 1, 10)
            x_c1, x_c2 = xt[:n], xt[n:]
            y_c1, y_c2 = yt[:n], yt[n:]

            # Surface points (xs, ys, zs):
            xs = np.outer(1 - v, x_c1) + np.outer(v, x_c2)
            ys = np.outer(1 - v, y_c1) + np.outer(v, y_c2)
            zs = tr.height * np.ones(xs.shape)
            fig.add_trace(
                go.Surface(
                    x=xs,
                    y=ys,
                    z=zs,
                    colorscale=[[0, 'grey'], [1, 'grey']],
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                    hoverinfo='skip',
                    showscale=False,
                )
            )

            # Perimeter points
            fig.add_trace(
                go.Scatter3d(
                    x=xt,
                    y=yt,
                    z=np.zeros_like(xt),
                    mode='lines',
                    line=utcargs,
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                    hovertemplate='(%{x:.4f}, %{y:.4f})<extra>TR</extra>',
                )
            )

        logger.debug('Add trenches beds 3D shapes to figure.')
        tr = self._trenches[0]
        for bd in self._beds:
            xt, yt = bd.border
            xt, yt, *_ = self.transform_points(xt, yt, np.zeros_like(xt, dtype=np.float64))

            # Bed wall surface
            x = np.array([xt, xt])
            y = np.array([yt, yt])
            z = tr.height * np.array([np.ones_like(xt) - 0.015, np.ones_like(xt)])
            fig.add_trace(
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    colorscale=[[0, 'grey'], [1, 'grey']],
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                    hoverinfo='skip',
                    showscale=False,
                    opacity=0.6,
                )
            )
            # Bed floor surface
            if len(xt) % 2:
                xt = np.append(xt, xt[0])
                yt = np.append(yt, yt[0])

            n = len(xt) // 2
            v = np.linspace(0, 1, 10)
            x_c1, x_c2 = xt[:n], xt[n:]
            y_c1, y_c2 = yt[:n], yt[n:]

            # Surface points (xs, ys, zs):
            xs = np.outer(1 - v, x_c1) + np.outer(v, x_c2)
            ys = np.outer(1 - v, y_c1) + np.outer(v, y_c2)
            zs = tr.height * np.ones(xs.shape)
            fig.add_trace(
                go.Surface(
                    x=xs,
                    y=ys,
                    z=zs,
                    colorscale=[[0, 'grey'], [1, 'grey']],
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                    hoverinfo='skip',
                    showscale=False,
                )
            )
            # Bed perimeter points
            fig.add_trace(
                go.Scatter3d(
                    x=xt,
                    y=yt,
                    z=tr.height * np.ones_like(xt),
                    mode='lines',
                    line=utcargs,
                    showlegend=False,
                    name='Trench',
                    legendgroup='tc',
                    hovertemplate='(%{x:.4f}, %{y:.4f})<extra>TR</extra>',
                )
            )
        return fig


class WaveguideWriter(Writer):
    """Waveguide Writer class."""

    __slots__ = ('dirname', '_obj_list', '_param', '_export_path', '_fabtime')

    def __init__(self, param: dict[str, Any], objects: list[Waveguide] | None = None, **kwargs: Any | None) -> None:
        p = copy.deepcopy(param)
        p.update(kwargs)

        super().__init__(**p)

        self._obj_list: list[Waveguide] = [] if objects is None else flatten(listcast(objects))
        self._param: dict[str, Any] = p
        self._export_path = self.CWD / (self.export_dir or '')
        self._fabtime: float = 0.0

    @property
    def objs(self) -> list[Any]:
        """Waveguide objects.

        Property for returning the Waveguide objects contained inside a WaveguideWriter.

        Returns
        -------
        list
           List of Waveguide objects.
        """
        return self._obj_list

    @property
    def fab_time(self) -> float:
        """Waveguide fabrication time.

        Returns
        -------
        float
           Total waveguide fabrication time [s].
        """
        logger.debug(f'Return fabrication time = {self._fabtime}.')
        return self._fabtime

    def add(self, objs: Waveguide | list[Waveguide]) -> None:
        """Append Waveguide objects.

        Parameters
        ----------
        objs: Waveguide
            Waveguide object to be added to object list.

        Returns
        -------
        None.
        """

        objs_cast = listcast(objs)
        if all(
            isinstance(wg, Waveguide) or (isinstance(wg, list) and all(isinstance(x, Waveguide) for x in wg))
            for wg in objs_cast
        ):
            self._obj_list.extend(objs_cast)
            logger.debug('Waveguide added to _obj_list.')
        else:
            logger.error('The objects must be of Waveguide type. Given wrong type.')
            raise TypeError('The objects must be of Waveguide type. Given wrong type.')

    def plot2d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 2D.

        2D plot of the Waveguide objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Waveguide
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored Waveguide.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot2d_wg(fig=fig, show_shutter_close=show_shutter_close, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Update figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot2d_wg(fig=fig, show_shutter_close=show_shutter_close, style=style)
        x0, y0, x1, y1 = self._get_glass_borders()
        fig = plot2d_base_layer(fig, x0=x0, y0=y0, x1=x1, y1=y1)  # Add glass, shift_origin and axis elements
        return fig

    def plot3d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 3D.

        3D plot of the Waveguide objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Waveguide
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored Waveguide.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot3d_wg(fig=fig, show_shutter_close=show_shutter_close, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Update figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot3d_wg(fig=fig, show_shutter_close=show_shutter_close, style=style)
        fig = plot3d_base_layer(fig)  # Add glass, shift_origin and axis elements
        return fig

    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Function for the compilation of Waveguide objects. The function produces a *single file* containing all the
        instructions of the waveguides.

        Parameters
        ----------
        filename: str, optional
            Name of the .pgm file. The default value is ``self.filename``.
        verbose: bool, optional
            Boolean flag, if ``True`` some information about the exporting procedures are printed. The default value is
            ``False``.

        Returns
        -------
        None.

        See Also
        --------
        ``femto.pgmcompiler.PGMCompiler`` : class that convert lists of points to PGM file.
        """

        if not self.objs:
            logger.debug('No object in current writer, no PGM file created.')
            return

        _wg_fab_time = 0.0
        fn = self.filename if filename is None else filename

        if 'buffered' in self._param and self._param['buffered'] is True:
            # esporta le guide numerate nella cartella che si chiama filename e genera un chiamatutto
            fn = pathlib.Path(fn).stem
            pathlib.Path(fn).mkdir(exist_ok=True)

            repeat_per_wg = []
            for index, wg in enumerate(listcast(self.objs)):
                logger.debug(f'Export {wg}.')

                wg_fn = f'WG_{index + 1:03}.pgm'
                repeat_per_wg.append((wg_fn, wg.scan))
                G = PGMCompiler.from_dict(self._param, filename=wg_fn, export_dir=fn, verbose=verbose)
                G.comment('WAIT UNTIL 250 LINES ARE LOADED IN THE BUFFER.')
                G.instruction('WAIT (DATAITEM_QueueLineCount > 250)')
                G.instruction('\n')
                G._enter_axis_rotation()
                # Compute fabrication time using transformed points (includes movement + dwell)
                _wg_fab_time += G.compute_movement_time(wg.points)
                G.write(wg.points)
                G._exit_axis_rotation()
                G.close()
                del G

            parameters = copy.deepcopy(self._param)
            parameters['filename'] = f'FARCALL_{str(fn).upper()}.pgm'
            parameters['export_dir'] = fn

            gcode_farcall = PGMCompiler(**parameters)
            gcode_farcall.instruction('; FARCALL PROGRAM\n; ---------------\n')
            for wg_file, scn in repeat_per_wg:
                gcode_farcall.comment(f' {wg_file.split(".")[0].replace("_", " ").upper()} '.center(20, '-'))
                # TODO: questo non dovrebbe servire
                # gcode_farcall.load_program(str(wg_file), task_id=2)
                with gcode_farcall.repeat(scn):
                    gcode_farcall.bufferedcall(wg_file)
                    gcode_farcall.dwell(self.short_pause)
                gcode_farcall.remove_program(wg_file)
                gcode_farcall.dwell(self.short_pause)
            gcode_farcall.go_origin()
            gcode_farcall.close()
            _wg_fab_time += gcode_farcall.total_dwell_time
        else:
            fn = pathlib.Path(fn).stem + '_WG.pgm'
            with PGMCompiler.from_dict(self._param, filename=fn, verbose=verbose) as G:
                for bunch in self.objs:
                    with G.repeat(listcast(bunch)[0].scan):
                        for wg in listcast(bunch):
                            # Compute fabrication time using transformed points (includes movement + dwell)
                            _wg_fab_time += G.compute_movement_time(wg.points)
                            G.write(wg.points)
                G.go_init()
                _wg_fab_time += G.total_dwell_time
            del G

        self._fabtime = _wg_fab_time
        string = '{:.<49} {}'.format(
            'Estimated waveguides fabrication time: ', datetime.timedelta(seconds=int(self._fabtime))
        )
        logger.info(string)
        self._instructions.clear()

    def _plot2d_wg(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """2D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for each Waveguide
        stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the waveguide traces.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style : dict
            Dictionary containing all the styling parameters of the waveguide.

        Returns
        -------
        go.Figure
            Input figure with added waveguide traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scattergl : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = {}
        default_wgargs = {'dash': 'solid', 'color': '#0000FF', 'width': 1.75}
        wg_args = {**default_wgargs, **style}
        sc_args = {'dash': 'dot', 'color': '#0000FF', 'width': 0.5}

        logger.debug('Add waveguides to figure.')
        for wg in listcast(flatten(self._obj_list)):
            logger.debug('Add shutter open trace to figure.')
            x_wg, y_wg, z_wg, _, s = wg.points
            x, y, z = self.transform_points(x_wg, y_wg, z_wg)
            xo = split_mask(x, s.astype(bool))
            yo = split_mask(y, s.astype(bool))
            zo = split_mask(z, s.astype(bool))

            # decide if first trace of this writer appears in legend
            first = first_legend(fig, 'wg')
            for xoo, yoo, zoo in zip(xo, yo, zo):
                fig.add_trace(
                    go.Scattergl(
                        x=list(xoo),
                        y=list(yoo),
                        mode='lines',
                        line=wg_args,
                        customdata=zoo,
                        hovertemplate='(%{x:.4f}, %{y:.4f}, %{customdata:.4f})<extra>WG</extra>',
                        showlegend=first,
                        name='Waveguides',
                        legendgroup='wg',
                    )
                )
                first = False
            logger.debug('Add shutter close trace to figure.')
            if show_shutter_close:
                xc = split_mask(x, ~s.astype(bool))
                yc = split_mask(y, ~s.astype(bool))
                first = first_legend(fig, 'shutter_close')
                for x, y in zip(xc, yc):
                    fig.add_trace(
                        go.Scattergl(
                            x=x,
                            y=y,
                            mode='lines',
                            line=sc_args,
                            hoverinfo='none',
                            showlegend=first,
                            name='Close Shutter',
                            legendgroup='shutter_close',
                        )
                    )
                    first = False
        return fig

    def _plot3d_wg(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """3D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a 3D trace to the figure for each
        Waveguide stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the waveguide traces.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style : dict
            Dictionary containing all the styling parameters of the waveguide.

        Returns
        -------
        go.Figure
            Input figure with added waveguide traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scatter3d : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_wgargs = {'dash': 'solid', 'color': '#0000FF', 'width': 1.5}
        wg_args = {**default_wgargs, **style}
        sc_args = {'dash': 'dot', 'color': '#0000FF', 'width': 0.5}

        logger.debug('Add waveguides to figure.')
        for wg in listcast(flatten(self._obj_list)):
            x_wg, y_wg, z_wg, _, s = wg.points
            x, y, z = self.transform_points(x_wg, y_wg, z_wg)
            xo = split_mask(x, s.astype(bool))
            yo = split_mask(y, s.astype(bool))
            zo = split_mask(z, s.astype(bool))
            logger.debug('Add shutter open trace.')

            first = first_legend(fig, 'wg')
            for x, y, z in zip(xo, yo, zo):
                fig.add_trace(
                    go.Scatter3d(
                        x=x,
                        y=y,
                        z=z,
                        mode='lines',
                        line=wg_args,
                        hovertemplate='(%{x:.4f}, %{y:.4f}, %{z:.4f})<extra>WG</extra>',
                        showlegend=first,
                        name='Waveguides',
                        legendgroup='wg',
                    )
                )
                first = False

            if show_shutter_close:
                logger.debug('Add shutter close trace.')
                xc = split_mask(x, ~s.astype(bool))
                yc = split_mask(y, ~s.astype(bool))
                zc = split_mask(z, ~s.astype(bool))

                first = first_legend(fig, 'shutter_close')
                for x, y, z in zip(xc, yc, zc):
                    fig.add_trace(
                        go.Scatter3d(
                            x=x,
                            y=y,
                            z=z,
                            mode='lines',
                            line=sc_args,
                            hoverinfo='none',
                            showlegend=first,
                            name='Close Shutter',
                            legendgroup='shutter_close',
                        )
                    )
                    first = False
        return fig


class NasuWriter(Writer):
    """NasuWaveguide Writer class."""

    __slots__ = ('dirname', '_obj_list', '_param', '_export_path', '_fabtime')

    def __init__(self, param: dict[str, Any], objects: list[NasuWaveguide] | None = None, **kwargs: Any | None) -> None:
        p = copy.deepcopy(param)
        p.update(kwargs)

        super().__init__(**p)

        self._obj_list: list[NasuWaveguide] = flatten(listcast(objects)) if objects is not None else []
        self._param: dict[str, Any] = p
        self._export_path = self.CWD / (self.export_dir or '')
        self._fabtime: float = 0.0

    @property
    def objs(self) -> list[Any]:
        """NasuWaveguide objects.

        Property for returning the NasuWaveguide objects contained inside a NasuWaveguideWriter.

        Returns
        -------
        list
           List of NasuWaveguide objects.
        """
        return self._obj_list

    @property
    def fab_time(self) -> float:
        """Nasu waveguides fabrication time.

        Returns
        -------
        float
           Total Nasu waveguides fabrication time [s].
        """
        logger.debug(f'Return fabrication time = {self._fabtime}.')
        return self._fabtime

    def add(self, objs: NasuWaveguide | list[NasuWaveguide]) -> None:
        """Append NasuWaveguide objects.

        Parameters
        ----------
        objs: NasuWaveguide | list[NasuWaveguide]
            Waveguide object to be added to object list.

        Returns
        -------
        None.
        """

        objs_cast = flatten(listcast(objs))
        if all(isinstance(wg, NasuWaveguide) for wg in objs_cast):
            self._obj_list.extend(objs_cast)
            logger.debug('Waveguide added to _obj_list.')
        else:
            logger.error('The objects must be of NasuWaveguide type. Given wrong type.')
            raise TypeError('The objects must be of NasuWaveguide type. Given wrong type.')

    def plot2d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 2D.

        2D plot of the NasuWaveguide objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the
            NasuWaveguide objects stored in the Writer class. If a figure is provided it is updated by adding the
            stored objects. The default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored NasuWaveguide.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot2d_nwg(fig=fig, show_shutter_close=show_shutter_close, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot2d_nwg(fig=fig, show_shutter_close=show_shutter_close, style=style)
        x0, y0, x1, y1 = self._get_glass_borders()
        fig = plot2d_base_layer(fig, x0=x0, y0=y0, x1=x1, y1=y1)  # Add glass, shift_origin and axis elements
        return fig

    def plot3d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 3D.

        3D plot of the NasuWaveguide objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the
            NasuWaveguide objects stored in the Writer class. If a figure is provided it is updated by adding the
            stored objects. The default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored NasuWaveguide.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot3d_nwg(fig=fig, show_shutter_close=show_shutter_close, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot3d_nwg(fig=fig, show_shutter_close=show_shutter_close, style=style)
        fig = plot3d_base_layer(fig)  # Add glass, shift_origin and axis elements
        return fig

    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Function for the compilation of NasuWaveguide objects. The function produces a *single file* containing all the
        instructions of the waveguides.

        Parameters
        ----------
        filename: str, optional
            Name of the .pgm file. The default value is ``self.filename``.
        verbose : bool, optional
            Boolean flag, if ``True`` some information about the exporting procedures are printed. The default value is
            ``False``.

        Returns
        -------
        None.

        See Also
        --------
        ``femto.pgmcompiler.PGMCompiler`` : class that convert lists of points to PGM file.
        """

        if not self._obj_list:
            logger.debug('No object in current writer, no PGM file created.')
            return

        _nwg_fab_time = 0.0
        fn = self.filename if filename is None else filename
        fn = pathlib.Path(fn).stem + '_NASU.pgm'

        with PGMCompiler.from_dict(self._param, filename=fn, verbose=verbose) as G:
            for nwg in self._obj_list:
                for shift in nwg.adj_scan_order:
                    dx, dy, dz = nwg.adj_scan_shift
                    coord_shift = np.array([dx, dy, dz, 0, 0]).reshape(-1, 1)
                    points = nwg.points + shift * coord_shift
                    logger.debug(f'Export {nwg}.')
                    # Compute fabrication time using transformed points (includes movement + dwell)
                    _nwg_fab_time += G.compute_movement_time(points)
                    G.write(points)
            G.go_init()
            _nwg_fab_time += G.total_dwell_time
        del G

        self._fabtime = _nwg_fab_time
        string = '{:.<49} {}'.format(
            'Estimated Nasu waveguides fabrication time: ', datetime.timedelta(seconds=int(self._fabtime))
        )
        logger.info(string)
        self._instructions.clear()

    def _plot2d_nwg(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """2D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for each
        NasuWaveguide stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the Nasu waveguide traces.
        style : dict
            Dictionary containing all the styling parameters of the Nasu waveguide.

        Returns
        -------
        go.Figure
            Input figure with added Nasu waveguide traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scattergl : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_wgargs = {'dash': 'solid', 'color': '#0000ff', 'width': 1.5}
        wg_args = {**default_wgargs, **style}
        sc_args = {'dash': 'dot', 'color': '#0000ff', 'width': 0.5}

        logger.debug('Add Nasu waveguides to figure.')
        for nwg in listcast(flatten(self._obj_list)):
            for shift in nwg.adj_scan_order:
                dx, dy, dz = nwg.adj_scan_shift
                coord_shift = np.array([dx, dy, dz, 0, 0]).reshape(-1, 1)
                x_wg, y_wg, z_wg, _, s = nwg.points + shift * coord_shift
                x, y, _ = self.transform_points(x_wg, y_wg, z_wg)
                xo = split_mask(x, s.astype(bool))
                yo = split_mask(y, s.astype(bool))

                # decide if first trace of this writer appears in legend
                first = first_legend(fig, 'nasu_wg')
                for xoo, yoo in zip(xo, yo):
                    fig.add_trace(
                        go.Scattergl(
                            x=list(xoo),
                            y=list(yoo),
                            mode='lines',
                            line=wg_args,
                            showlegend=first,
                            name='Nasu Waveguides',
                            legendgroup='nasu_wg',
                            hovertemplate='(%{x:.4f}, %{y:.4f})<extra>WG</extra>',
                        )
                    )
                    first = False

                if show_shutter_close:
                    xc = split_mask(x, ~s.astype(bool))
                    yc = split_mask(y, ~s.astype(bool))
                    first = first_legend(fig, 'shutter_close')
                    for x, y in zip(xc, yc):
                        fig.add_trace(
                            go.Scattergl(
                                x=x,
                                y=y,
                                mode='lines',
                                line=sc_args,
                                hoverinfo='none',
                                showlegend=first,
                                name='Close Shutter',
                                legendgroup='shutter_close',
                            )
                        )
                        first = False
        return fig

    def _plot3d_nwg(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """3D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a 3D trace to the figure for each
        NasuWaveguide stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the Nasu waveguide traces.
        style : dict
            Dictionary containing all the styling parameters of the Nasu waveguide.

        Returns
        -------
        go.Figure
            Input figure with added waveguide traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scatter3d : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_wgargs = {'dash': 'solid', 'color': '#0000ff', 'width': 1.5}
        wg_args = {**default_wgargs, **style}
        sc_args = {'dash': 'dot', 'color': '#0000ff', 'width': 0.5}

        logger.debug('Add waveguides to figure.')
        for nwg in listcast(flatten(self._obj_list)):
            for shift in nwg.adj_scan_order:
                dx, dy, dz = nwg.adj_scan_shift
                coord_shift = np.array([dx, dy, dz, 0, 0]).reshape(-1, 1)
                x_wg, y_wg, z_wg, _, s = nwg.points + shift * coord_shift
                x, y, z = self.transform_points(x_wg, y_wg, z_wg)
                xo = split_mask(x, s.astype(bool))
                yo = split_mask(y, s.astype(bool))
                zo = split_mask(z, s.astype(bool))

                first = first_legend(fig, 'nasu_wg')
                for x, y, z in zip(xo, yo, zo):
                    fig.add_trace(
                        go.Scatter3d(
                            x=x,
                            y=y,
                            z=z,
                            mode='lines',
                            line=wg_args,
                            hovertemplate='(%{x:.4f}, %{y:.4f}, %{z:.4f})<extra>WG</extra>',
                            showlegend=first,
                            name='Nasu Waveguides',
                            legendgroup='nasu_wg',
                        )
                    )
                first = False

                if show_shutter_close:
                    xc = split_mask(x, ~s.astype(bool))
                    yc = split_mask(y, ~s.astype(bool))
                    zc = split_mask(z, ~s.astype(bool))

                    first = first_legend(fig, 'shutter_close')
                    for x, y, z in zip(xc, yc, zc):
                        fig.add_trace(
                            go.Scatter3d(
                                x=x,
                                y=y,
                                z=z,
                                mode='lines',
                                line=sc_args,
                                hoverinfo='none',
                                showlegend=first,
                                name='Close Shutter',
                                legendgroup='shutter_close',
                            )
                        )
                        first = False
        return fig


class MarkerWriter(Writer):
    """Marker Writer class."""

    __slots__ = ('dirname', '_obj_list', '_param', '_export_path', '_fabtime')

    def __init__(self, param: dict[str, Any], objects: list[Marker] | None = None, **kwargs: Any | None) -> None:
        p = copy.deepcopy(param)
        p.update(kwargs)

        super().__init__(**p)

        self._obj_list: list[Marker] = flatten(listcast(objects)) if objects is not None else []
        self._param: dict[str, Any] = p
        self._export_path = self.CWD / (self.export_dir or '')
        self._fabtime: float = 0.0

    @property
    def objs(self) -> list[Any]:
        """Marker objects.

        Property for returning the Marker objects contained inside a MarkerWriter.

        Returns
        -------
        list
           List of Marker objects.
        """
        return self._obj_list

    @property
    def fab_time(self) -> float:
        """Marker fabrication time.

        Returns
        -------
        float
           Total marker fabrication time [s].
        """
        logger.debug(f'Return fabrication time = {self._fabtime}.')
        return self._fabtime

    def add(self, objs: Marker | list[Marker]) -> None:
        """Add Marker objects.

        Parameters
        ----------
        objs: Marker | list[Marker]
            Marker object to be added to object list.

        Returns
        -------
        None.
        """

        objs_cast = flatten(listcast(objs))
        if not all(isinstance(obj, Marker) for obj in objs_cast):
            logger.error('The objects must be of Marker type. Given wrong type.')
            raise TypeError('The objects must be of Marker type. Given wrong type.')
        self._obj_list.extend(objs_cast)
        logger.debug('Marker added to _obj_list.')

    def plot2d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 2D.

        2D plot of the Marker objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Marker
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored Marker.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot2d_mk(fig=fig, show_shutter_close=show_shutter_close, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot2d_mk(fig=fig, style=style)
        x0, y0, x1, y1 = self._get_glass_borders()
        fig = plot2d_base_layer(fig, x0=x0, y0=y0, x1=x1, y1=y1)  # Add glass, shift_origin and axis elements
        return fig

    def plot3d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 3D.

        3D plot of the Marker objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the Marker
            objects stored in the Writer class. If a figure is provided it is updated by adding the stored objects. The
            default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored Marker.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot3d_mk(fig=fig, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = go.Figure()
        logger.debug('Update figure.')
        fig = self._plot3d_mk(fig=fig, style=style)
        fig = plot3d_base_layer(fig)  # Add glass, shift_origin and axis elements
        return fig

    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Function for the compilation of Marker objects. The function produces a *single file* containing all the
        instructions of the markers and ablations.

        Parameters
        ----------
        filename: str, optional
            Name of the .pgm file. The default value is ``self.filename``.
        verbose : bool, optional
            Boolean flag, if ``True`` some information about the exporting procedures are printed. The default value is
            ``False``.

        Returns
        -------
        None.

        See Also
        --------
        ``femto.pgmcompiler.PGMCompiler`` : class that convert lists of points to PGM file.
        """

        if not self._obj_list:
            logger.debug('No object in current writer, no PGM file created.')
            return

        _mk_fab_time = 0.0
        fn = self.filename if filename is None else filename
        fn = pathlib.Path(fn).stem + '_MK.pgm'

        with PGMCompiler.from_dict(self._param, filename=fn, verbose=verbose) as G:
            for idx, mk in enumerate(flatten(self._obj_list)):
                logger.debug(f'Export {mk}.')
                with G.repeat(mk.scan):
                    # Compute fabrication time using transformed points (includes movement + dwell)
                    _mk_fab_time += G.compute_movement_time(mk.points)
                    G.comment(f'MARKER {idx + 1}')
                    G.write(mk.points)
                    G.comment('')
            G.go_origin()
            _mk_fab_time += G.total_dwell_time
        del G

        self._fabtime = _mk_fab_time
        string = '{:.<49} {}'.format(
            'Estimated markers fabrication time: ', datetime.timedelta(seconds=int(self._fabtime))
        )
        logger.info(string)
        self._instructions.clear()

    def _plot2d_mk(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """2D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for each
        Marker stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the marker traces.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style : dict
            Dictionary containing all the styling parameters of the marker.

        Returns
        -------
        go.Figure
            Input figure with added marker traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scattergl : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_mkargs = {'dash': 'solid', 'color': '#000000', 'width': 2.0}
        mk_args = {**default_mkargs, **style}
        sc_args = {'dash': 'dot', 'color': '#000000', 'width': 0.5}

        logger.debug('Add marker trace to figure.')
        for mk in self._obj_list:
            x_mk, y_mk, z_mk, _, s = mk.points
            x, y, z = self.transform_points(x_mk, y_mk, z_mk)
            xo = split_mask(x, s.astype(bool))
            yo = split_mask(y, s.astype(bool))

            first = first_legend(fig, 'mk')
            for x, y in zip(xo, yo):
                fig.add_trace(
                    go.Scattergl(
                        x=x,
                        y=y,
                        mode='lines',
                        line=mk_args,
                        showlegend=first,
                        name='Marker',
                        legendgroup='mk',
                        hovertemplate='(%{x:.4f}, %{y:.4f})<extra>MK</extra>',
                    )
                )
            first = False

            logger.debug('Add shutter close trace to figure.')
            if show_shutter_close:
                xc = split_mask(x, ~s.astype(bool))
                yc = split_mask(y, ~s.astype(bool))

                first = first_legend(fig, 'shutter_close')
                for x, y in zip(xc, yc):
                    fig.add_trace(
                        go.Scattergl(
                            x=x,
                            y=y,
                            mode='lines',
                            line=sc_args,
                            hoverinfo='none',
                            showlegend=first,
                            name='Close Shutter',
                            legendgroup='shutter_close',
                        )
                    )
                first = False
        return fig

    def _plot3d_mk(
        self, fig: go.Figure, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """3D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a 3D trace to the figure for each
        Marker stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the marker traces.
        show_shutter_close : bool, optional
            Boolean flag, if ``True`` the movements with closed shutter are represented. The default value is ``False``.
        style : dict
            Dictionary containing all the styling parameters of the marker.

        Returns
        -------
        go.Figure
            Input figure with added marker traces.

        See Also
        --------
        go.Figure : Plotly's figure object.
        go.Scatter3d : Plotly's method to trace paths and lines.
        """

        if style is None:
            style = dict()
        default_mkargs = {'dash': 'solid', 'color': '#000000', 'width': 2.0}
        mk_args = {**default_mkargs, **style}
        sc_args = {'dash': 'dot', 'color': '#000000', 'width': 0.5}

        logger.debug('Add marker trace to figure.')
        for mk in self._obj_list:
            x_mk, y_mk, z_mk, _, s = mk.points
            x, y, z = self.transform_points(x_mk, y_mk, z_mk)
            xo = split_mask(x, s.astype(bool))
            yo = split_mask(y, s.astype(bool))
            zo = split_mask(z, s.astype(bool))

            first = first_legend(fig, 'mk')
            for x, y, z in zip(xo, yo, zo):
                fig.add_trace(
                    go.Scatter3d(
                        x=x,
                        y=y,
                        z=z,
                        mode='lines',
                        line=mk_args,
                        hovertemplate='<extra>MK</extra>',
                        showlegend=first,
                        name='Marker',
                        legendgroup='mk',
                    )
                )
                first = False

            if show_shutter_close:
                logger.debug('Add shutter close trace.')
                xc = split_mask(x, ~s.astype(bool))
                yc = split_mask(y, ~s.astype(bool))
                zc = split_mask(z, ~s.astype(bool))

                first = first_legend(fig, 'shutter_close')
                for x, y, z in zip(xc, yc, zc):
                    fig.add_trace(
                        go.Scatter3d(
                            x=x,
                            y=y,
                            z=z,
                            mode='lines',
                            line=sc_args,
                            hoverinfo='none',
                            showlegend=first,
                            name='Close Shutter',
                            legendgroup='shutter_close',
                        )
                    )
                    first = False
        return fig


class PatchWriter(Writer):
    """Patch Writer class."""

    __slots__ = ('_obj_list', '_param', '_export_path', '_fabtime')

    def __init__(
        self, param: dict[str, Any], objects: PatchLayer | list[PatchLayer] | None = None, **kwargs: Any | None
    ) -> None:
        p = copy.deepcopy(param)
        p.update(kwargs)

        super().__init__(**p)

        self._obj_list: list[PatchLayer] = [] if objects is None else flatten(listcast(objects))
        self._param: dict[str, Any] = p
        self._export_path = self.CWD / (self.export_dir or '')
        self._fabtime: float = 0.0

    @property
    def objs(self) -> list[PatchLayer]:
        """PatchLayer objects.

        Returns the PatchLayer objects contained inside a PatchWriter.

        Returns
        -------
        list
           List of PatchLayer objects.
        """
        return self._obj_list

    @property
    def fab_time(self) -> float:
        """Laser fabrication time.

        Patches are fabricated via photolithography, so the laser fabrication time is always zero.

        Returns
        -------
        float
           Total laser fabrication time [s].
        """
        logger.debug(f'Return fabrication time = {self._fabtime}.')
        return self._fabtime

    def add(self, objs: PatchLayer | list[PatchLayer]) -> None:
        """Append PatchLayer objects.

        Parameters
        ----------
        objs: PatchLayer | list[PatchLayer]
            PatchLayer objects to be added to object list.

        Returns
        -------
        None.
        """
        for obj in flatten([objs]):
            if not isinstance(obj, PatchLayer):
                logger.error(f'The object must be a PatchLayer. {type(obj).__name__} was given.')
                raise TypeError(f'The object must be a PatchLayer. {type(obj).__name__} was given.')
            self._obj_list.append(obj)
            logger.debug('Append PatchLayer to _obj_list.')

    def plot2d(
        self, fig: go.Figure | None = None, show_shutter_close: bool = True, style: dict[str, Any] | None = None
    ) -> go.Figure:
        """Plot 2D.

        2D plot of the PatchLayer objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the
            PatchLayer objects stored in the Writer class. If a figure is provided it is updated by adding the stored
            objects. The default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Not used, patches are not written with the laser.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 2D plot of the stored PatchLayer.
        """

        # If existing figure is given as input parameter append to the figure and return it
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot2d_patch(fig=fig, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = self._plot2d_patch(fig=go.Figure(), style=style)
        x0, y0, x1, y1 = self._get_glass_borders()
        fig = plot2d_base_layer(fig, x0=x0, y0=y0, x1=x1, y1=y1)  # Add glass, shift_origin and axis elements
        return fig

    def plot3d(
        self,
        fig: go.Figure | None = None,
        show_shutter_close: bool = True,
        style: dict[str, Any] | None = None,
    ) -> go.Figure:
        """Plot 3D.

        3D plot of the borders of the PatchLayer objects contained in ``self._obj_list``.

        Parameters
        ----------
        fig : go.Figure, optional
            Optional plotly figure object, if no figure is provided a new one is created and updated with the
            PatchLayer objects stored in the Writer class. If a figure is provided it is updated by adding the stored
            objects. The default behaviour is creating a new figure.
        show_shutter_close : bool, optional
            Not used, patches are not written with the laser.
        style: dict(str, Any)
            Plotly compatible styles options for representing the objects.

        Returns
        -------
        go.Figure
            Plotly figure with the 3D plot of the stored PatchLayer.
        """
        if fig is not None:
            logger.debug('Update figure.')
            return self._plot3d_patch(fig=fig, style=style)

        # If fig is None create a new figure from scratch
        logger.debug('Create figure.')
        fig = self._plot3d_patch(fig=go.Figure(), style=style)
        fig = plot3d_base_layer(fig)  # Add glass, shift_origin and axis elements
        return fig

    def pgm(self, filename: str | None = None, verbose: bool = False) -> None:
        """Export to PGM file.

        Patches are not written with the laser, no PGM file is created. Use ``GDSWriter`` to export the masks.

        Parameters
        ----------
        filename: str, optional
            Not used.
        verbose : bool, optional
            Not used.

        Returns
        -------
        None.
        """
        logger.debug('PatchLayer objects are exported as GDS files, no PGM file created.')
        return None

    def _patches(self) -> list[tuple[str, str, str, list[geometry.Polygon]]]:
        """Name, legend group, color and shapes of the patches to plot."""
        return [
            ('Heater', 'heater', '#FFC700', [p for obj in self._obj_list for p in obj.heaters]),
            ('Contact', 'contact', '#D99B78', [p for obj in self._obj_list for p in obj.contacts + obj.marks]),
            ('Ground', 'ground', '#B87A58', [p for obj in self._obj_list for p in obj.grounds]),
        ]

    def _plot2d_patch(self, fig: go.Figure, style: dict[str, Any] | None = None) -> go.Figure:
        """2D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for each patch
        stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the patch traces.
        style : dict
            Dictionary containing all the styling parameters of the patches.

        Returns
        -------
        go.Figure
            Input figure with added patches traces.
        """
        if style is None:
            style = dict()

        logger.debug('Add patches shapes to figure.')
        for name, group, color, shapes in self._patches():
            plargs = {**{'fillcolor': color, 'mode': 'none', 'hoverinfo': 'none'}, **style}
            first = first_legend(fig, group)
            for shape in shapes:
                x, y = np.array(shape.exterior.coords).T
                x, y, *_ = self.transform_points(x, y, np.zeros_like(x, dtype=np.float64))
                fig.add_trace(
                    go.Scattergl(
                        x=x,
                        y=y,
                        fill='toself',
                        **plargs,
                        hovertemplate='(%{x:.4f}, %{y:.4f})<extra>PL</extra>',
                        showlegend=first,
                        name=name,
                        legendgroup=group,
                    )
                )
                first = False
        return fig

    def _plot3d_patch(self, fig: go.Figure, style: dict[str, Any] | None = None) -> go.Figure:
        """3D plot helper.

        The function takes a figure and a style dictionary as inputs, and adds a trace to the figure for the border of
        each patch stored in the ``Writer`` object.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure object to add the patch traces.
        style : dict
            Dictionary containing all the styling parameters of the patches.

        Returns
        -------
        go.Figure
            Input figure with added patches traces.
        """
        if style is None:
            style = dict()

        logger.debug('Add patches borders to figure.')
        for name, group, color, shapes in self._patches():
            plargs = {**{'color': color, 'width': 2.0}, **style}
            first = first_legend(fig, group)
            for shape in shapes:
                x, y = np.array(shape.exterior.coords).T
                x, y, z = self.transform_points(x, y, np.zeros_like(x, dtype=np.float64))
                fig.add_trace(
                    go.Scatter3d(
                        x=x,
                        y=y,
                        z=z,
                        mode='lines',
                        line=plargs,
                        hoverinfo='none',
                        showlegend=first,
                        name=name,
                        legendgroup=group,
                    )
                )
                first = False
        return fig


class GDSWriter:
    """GDS Writer class.

    The class converts any femto object to polygons and exports them to a GDS file. Heaters and contacts of the
    ``PatchLayer`` objects are the photolithography masks, all the other objects are added as a reference.
    """

    #: GDS layer and datatype of the reference objects
    layers: dict[str, tuple[int, int]] = {
        'trench': (10, 0),
        'waveguide': (11, 0),
        'marker': (12, 0),
        'sample': (99, 0),
    }

    def __init__(self, param: dict[str, Any], objects: Any = None, layers: dict[str, tuple[int, int]] | None = None):
        self._param: dict[str, Any] = copy.deepcopy(param)
        self._compiler = PGMCompiler.from_dict(self._param)
        self._objs: dict[str, list[Any]] = {}
        self.layers = {**type(self).layers, **(layers or {})}
        if objects is not None:
            self.add(objects)

    @property
    def objs(self) -> list[Any]:
        """List of all the objects that will be exported.

        Returns
        -------
        list
            List of femto objects.
        """
        return [obj for objs in self._objs.values() for obj in objs]

    def add(self, objs: Any, cell: str = 'base') -> None:
        """Add objects.

        Parameters
        ----------
        objs: femto object | list
            Object, or list of objects, to export.
        cell: str, optional
            Name of the cell of the GDS file that contains the objects. The default value is ``base``.

        Returns
        -------
        None.
        """
        elems = flatten([objs])
        for obj in elems:
            if not isinstance(obj, (PatchLayer, TrenchColumn, Marker, Waveguide)):
                logger.error(f'Objects of type {type(obj).__name__} cannot be exported to a GDS file.')
                raise TypeError(f'Objects of type {type(obj).__name__} cannot be exported to a GDS file.')
        self._objs.setdefault(cell, []).extend(elems)

    def gds(self, filename: str | None = None, view: str = 'top') -> pathlib.Path | None:
        """Export to GDS file.

        Coordinates in the file are in micrometers, with a resolution of 1 nm. The origin is the lower-left corner of
        the sample. The geometrical transformations applied to the G-Code (e.g. rotation, warp compensation) depend on
        the laser setup, so they are not applied to the GDS file.

        The top cell of the file contains the border of the sample and a cell for each group of objects.

        Parameters
        ----------
        filename: str, optional
            Name of the .gds file. The default value is the filename in the parameters dictionary.
        view: str, optional
            Side of the chip, either ``top`` or ``bottom``. If ``bottom`` the design is mirrored, as it is seen when the
            chip is turned over around the `x` axis. The default value is ``top``.

        Returns
        -------
        pathlib.Path
            Path of the GDS file, None if there are no objects to export.
        """
        _check_view(view)
        if not self.objs:
            logger.warning('No object to export, no GDS file created.')
            return None
        self._check()

        name = pathlib.Path(filename or self._compiler.filename)
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        top = lib.new_cell(self._cell_name(name.stem))
        used = {top.name}
        sample = geometry.box(0, 0, self._compiler.xsample, self._compiler.ysample)
        top.add(*self._polygons(sample, self.layers['sample'], view))
        for cell_name, objs in self._objs.items():
            # Names of the cells must be unique
            label = self._cell_name(cell_name)
            while label in used:
                label += '_'
            used.add(label)
            cell = lib.new_cell(label)
            top.add(gdstk.Reference(cell))
            for obj in objs:
                for shape, layer in self._shapes(obj):
                    cell.add(*self._polygons(shape, layer, view))

        path = self._compiler.CWD / (self._compiler.export_dir or '') / name.with_suffix('.gds')
        path.parent.mkdir(parents=True, exist_ok=True)
        lib.write_gds(path)
        logger.info(f'GDS file exported to "{path}".')
        return path

    @property
    def _mask_layers(self) -> list[tuple[int, int]]:
        """GDS layers of the photolithography masks."""
        patches = [obj for obj in self.objs if isinstance(obj, PatchLayer)] or [PatchLayer()]
        return sorted({tuple(la) for obj in patches for la in (obj.heater_layer, obj.contact_layer)})  # type: ignore

    def _check(self) -> None:
        """Check that all the shapes on the masks are correct and do not overlap."""
        patches = [obj for obj in self.objs if isinstance(obj, PatchLayer)]
        size = (self._compiler.xsample, self._compiler.ysample)
        for obj in patches:
            obj.check()
            if tuple(obj.samplesize) != size:
                logger.warning(f'The sample size of {obj} is {obj.samplesize}, the one of the device is {size}.')

        groups = [obj.contacts + obj.grounds + obj.heaters + obj.marks for obj in patches]
        groups.append([shape for obj in self.objs if isinstance(obj, Marker) for shape in obj.mask])
        for first, second in itertools.combinations(groups, 2):
            for a, b in itertools.product(first, second):
                if a.intersects(b):
                    p = a.intersection(b).representative_point()
                    logger.error(f'Shapes of different objects overlap at ({p.x:.3f}, {p.y:.3f}).')
                    raise ValueError(f'Shapes of different objects overlap at ({p.x:.3f}, {p.y:.3f}).')

    def _shapes(self, obj: Any) -> list[tuple[Any, tuple[int, int]]]:
        """Shapes of an object with their GDS layer."""
        if isinstance(obj, PatchLayer):
            heaters = [(shape, obj.heater_layer) for shape in obj.heaters + obj.marks]
            return heaters + [(shape, obj.contact_layer) for shape in obj.contacts + obj.grounds + obj.marks]
        if isinstance(obj, TrenchColumn):
            return [(tr.block.buffer(obj.beam_waist).simplify(5e-5), self.layers['trench']) for tr in obj]
        if isinstance(obj, Marker):
            lines = [(line, self.layers['marker']) for line in self._laser_lines(obj)]
            return lines + [(shape, layer) for shape in obj.mask for layer in self._mask_layers]
        return [(line, self.layers['waveguide']) for line in self._laser_lines(obj)]

    def _laser_lines(self, obj: Waveguide | NasuWaveguide | Marker, width: float = 0.004) -> list[Any]:
        """Shapes of the lines written by the laser with open shutter, just the part inside the sample."""
        x, y, _, _, s = obj.points
        sample = geometry.box(0, 0, self._compiler.xsample, self._compiler.ysample)
        lines = []
        for xs, ys in zip(split_mask(x, s.astype(bool)), split_mask(y, s.astype(bool))):
            points = list(dict.fromkeys(zip(xs.tolist(), ys.tolist())))
            if len(points) > 1:
                line = geometry.LineString(points).simplify(1e-5).buffer(width / 2, cap_style='flat')
                lines.append(line.intersection(sample))
        return lines

    def _polygons(self, shape: Any, layer: tuple[int, int], view: str) -> list[gdstk.Polygon]:
        """Convert a shape in [mm] to a list of GDS polygons in [um]. Holes are removed by splitting the polygon."""
        polygons = []
        for part in getattr(shape, 'geoms', [shape]):
            if not isinstance(part, geometry.Polygon) or part.is_empty:
                continue
            if view == 'bottom':
                part = affinity.scale(part, yfact=-1, origin=(0, self._compiler.ysample / 2))
            border = gdstk.Polygon(np.array(part.exterior.coords[:-1]) * 1e3, *layer)
            holes = [gdstk.Polygon(np.array(hole.coords[:-1]) * 1e3) for hole in part.interiors]
            if holes:
                pieces = gdstk.boolean(border, holes, 'not', precision=1e-4, layer=layer[0], datatype=layer[1])
                polygons.extend(pieces)
            else:
                polygons.append(border)
        return polygons

    @staticmethod
    def _cell_name(name: str) -> str:
        """Name with just the characters allowed by the GDS format."""
        return ''.join(c if c.isascii() and (c.isalnum() or c == '_') else '_' for c in name)[:32]


def main() -> None:
    """The main function of the script."""
    from femto.curves import circ, sin, spline_bridge
    from femto.waveguide import NasuWaveguide

    # Data
    param_wg: dict[str, Any] = dict(scan=6, speed=20, radius=15, pitch=0.080, int_dist=0.007, samplesize=(10, 3))
    param_gc: dict[str, Any] = dict(filename='testPGM.pgm', samplesize=param_wg['samplesize'])

    increment = [5.0, 0, 0]

    # Calculations
    mzi = []
    for index in range(2):
        wg = NasuWaveguide(adj_scan_shift=(0, 0.004, 0), **param_wg)
        wg.y_init = -wg.pitch / 2 + index * wg.pitch
        wg.start()
        wg.linear(increment)
        wg.bend(dy=(-1) ** index * 0.08, dz=(-1) ** index * 0.015, fx=spline_bridge)
        wg.bend(dy=(-1) ** (index + 1) * wg.dy_bend, dz=0, fx=circ)
        wg.bend(dy=(-1) ** index * wg.dy_bend, dz=0, fx=sin)
        wg.linear(increment)
        wg.end()
        mzi.append(wg)

    nwr = NasuWriter(param_gc, objects=mzi)
    fig = nwr.plot3d()
    fig.show()


if __name__ == '__main__':
    main()
