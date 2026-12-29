from __future__ import annotations

import copy
import math
from typing import Any

import attrs
import dill
import numpy as np
import numpy.typing as npt
import shapely
from femto import logger
from femto.helpers import flatten
from femto.helpers import listcast
from femto.trench import TrenchColumn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import affinity
from shapely import geometry
from shapely.ops import nearest_points
from shapely.ops import unary_union

# Define array type
nparray = npt.NDArray[np.float64]

# Octilinear directions, sorted counter-clockwise in steps of 45 degrees
DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
COMPASS = {'E': 0, 'NE': 1, 'N': 2, 'NW': 3, 'W': 4, 'SW': 5, 'S': 6, 'SE': 7}


@attrs.define(kw_only=True, repr=False, init=False)
class PatchLayer:
    """Class representing the heaters, contacts and pads patterned on top of the chip via photolithography.

    The trenches define the design. Each bridge of glass between two trenches hosts a resistor, which has a signal port
    on one side of the trench column and a ground port on the other side. The signal ports are connected to the pads at
    the edges of the chip, while all the ground ports of a column are connected to a ground that is not shared with the
    other columns.
    """

    samplesize: tuple[float, float] = (100, 50)  #: Dimensions of the sample (x `[mm]`, y `[mm]`).
    film_inset: float = 0.020  #: Distance of the heater film from the end of the trenches, signal side, [mm].
    film_overhang: float = 0.030  #: Length of the heater film beyond the end of the trenches, ground side, [mm].
    film_margin: float = 0.010  #: Length of the heater film beyond the outermost trenches along `y`, [mm].
    neck_width: float = 0.022  #: Width of the contacts between two trenches, [mm].
    lead_width: float = 0.045  #: Width of the contacts in the fan-out region, [mm].
    trunk_width: float = 0.090  #: Width of the contacts from the fan-out region to the pads, [mm].
    min_gap: float = 0.030  #: Minimum separation between two different contacts, [mm].
    clearance: float = 0.008  #: Distance between the ground and the end of the trenches, [mm].
    fan_step: float | None = None  #: Distance between the bends of nearby contacts. If None, it is computed, [mm].
    ground_width: float = 0.600  #: Width of the ground contact, [mm].
    ground_side: str = 'right'  #: Side of the trench column where the ground is placed, either `left` or `right`.
    pad_pitch: float = 0.270  #: Distance between the centers of nearby pads, [mm].
    pad_size: tuple[float, float] = (0.170, 3.500)  #: Dimensions of the pads (x `[mm]`, y `[mm]`).
    pad_margin: float = 0.300  #: Distance of the pads from the edge of the sample, [mm].
    pad_shape: geometry.Polygon | None = None  #: Custom shape of the pads. If given, `pad_size` is not used.
    corner_marks: bool = True  #: Flag, if True the corners of the trench columns are used as alignment marks.
    mirror: bool = False  #: Flag, if True the mask is mirrored along `x` (sample written from the opposite facet).
    heater_layer: tuple[int, int] = (1, 0)  #: GDS layer and datatype of the heaters.
    contact_layer: tuple[int, int] = (2, 0)  #: GDS layer and datatype of contacts and pads.
    trench_layer: tuple[int, int] = (10, 0)  #: GDS layer and datatype of the trenches, just for reference.
    waveguide_layer: tuple[int, int] = (11, 0)  #: GDS layer and datatype of the waveguides, just for reference.
    marker_layer: tuple[int, int] = (12, 0)  #: GDS layer and datatype of the laser markers, just for reference.
    sample_layer: tuple[int, int] = (99, 0)  #: GDS layer and datatype of the sample outline, just for reference.

    _id: str = attrs.field(alias='_id', default='PL')  #: PatchLayer ID.
    _heaters: list[geometry.Polygon] = attrs.field(alias='_heaters', factory=list)  #: List of heater films.
    _contacts: list[geometry.Polygon] = attrs.field(alias='_contacts', factory=list)  #: List of signal contacts.
    _grounds: list[geometry.Polygon] = attrs.field(alias='_grounds', factory=list)  #: List of ground contacts.
    _marks: list[geometry.Polygon] = attrs.field(alias='_marks', factory=list)  #: List of alignment marks.
    _trenches: list[geometry.Polygon] = attrs.field(alias='_trenches', factory=list)  #: List of ablated areas.
    _obstacles: list[geometry.Polygon] = attrs.field(alias='_obstacles', factory=list)  #: List of forbidden areas.
    _ports: list[tuple[float, float]] = attrs.field(alias='_ports', factory=list)  #: List of signal ports.

    def __init__(self, **kwargs: Any) -> None:
        filtered: dict[str, Any] = {
            att.name: kwargs[att.name]
            for att in self.__attrs_attrs__  # type: ignore[attr-defined]
            if att.name in kwargs
        }
        self.__attrs_init__(**filtered)  # type: ignore[attr-defined]

    def __attrs_post_init__(self) -> None:
        self._check_side(self.ground_side)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}@{id(self) & 0xFFFFFF:x}'

    @classmethod
    def from_dict(cls: type[PatchLayer], param: dict[str, Any], **kwargs: Any | None) -> PatchLayer:
        """Create an instance of the class from a dictionary.

        It takes a class and a dictionary, and returns an instance of the class with the dictionary keys as the
        instance attributes.

        Parameters
        ----------
        param: dict
            Dictionary mapping values to class attributes.
        kwargs: optional
            Series of keyword arguments that will be used to update the param file before the instantiation of the
            class.

        Returns
        -------
        PatchLayer
            Instance of class.
        """
        # Update parameters with kwargs
        p = copy.deepcopy(param)
        if kwargs:
            p.update(kwargs)

        logger.debug(f'Create {cls.__name__} object from dictionary.')
        return cls(**p)

    @classmethod
    def load(cls: type[PatchLayer], pickle_file: str) -> PatchLayer:
        """Create an instance of the class from a pickle file.

        The load function takes a class and a pickle file name, and returns an instance of the class with the
        dictionary's keys as the instance's attributes.

        Parameters
        ----------
        pickle_file: str
            Filename of the pickle_file.

        Returns
        -------
        Instance of class.
        """

        logger.info(f'Load {cls.__name__} object from pickle file.')
        with open(pickle_file, 'rb') as f:
            tmp = dill.load(f)
            logger.debug(f'{f} file loaded.')
        return cls.from_dict(tmp)

    @property
    def id(self) -> str:
        """Object ID.

        The property returns the ID of a given object.

        Returns
        -------
        str
            The ID of the object.
        """
        return self._id

    @property
    def heaters(self) -> list[geometry.Polygon]:
        """List of heater films.

        The films are continuous over the trench columns, the trenches divide each film into resistors.

        Returns
        -------
        list[geometry.Polygon]
            List of the polygons in the heater layer.
        """
        return self._heaters

    @property
    def contacts(self) -> list[geometry.Polygon]:
        """List of signal contacts, each one is a single polygon from the resistor to the pad.

        Returns
        -------
        list[geometry.Polygon]
            List of signal contacts.
        """
        return self._contacts

    @property
    def grounds(self) -> list[geometry.Polygon]:
        """List of ground contacts, one for each trench column.

        Returns
        -------
        list[geometry.Polygon]
            List of ground contacts.
        """
        return self._grounds

    @property
    def marks(self) -> list[geometry.Polygon]:
        """List of the marks used to align the masks to the corners of the trench columns.

        Returns
        -------
        list[geometry.Polygon]
            List of alignment marks.
        """
        return self._marks

    @property
    def ports(self) -> list[tuple[float, float]]:
        """List of signal ports, sorted by column and by increasing `y`-coordinate.

        Returns
        -------
        list[tuple[float, float]]
            (`x`, `y`) coordinates of the signal ports [mm].
        """
        return self._ports

    # Design methods
    def heat_from_trenches(
        self,
        columns: TrenchColumn | list[TrenchColumn],
        remove: list[int] | None = None,
        ground_side: str | None = None,
        pads: list[tuple[float, float]] | None = None,
        wire: bool = True,
    ) -> None:
        """Define heaters and contacts from trench columns.

        A resistor is placed on each bridge between two trenches. Half of the signal contacts are routed to the pads on
        the top edge of the sample, the other half to the ones on the bottom edge. All the resistors of a column share
        the same ground contact, which goes around the column and reaches both the edges.

        Resistors are numbered such that the one with lowest `y` coordinate has index 0, the one with second-lowest
        `y` coordinate has index 1 and so on. The same numbering is used for all the given columns.

        Parameters
        ----------
        columns : TrenchColumn | list[TrenchColumn]
            Trench columns used to define the heaters.
        remove : list[int], optional
            List of indices of the resistors to be removed from each column.
        ground_side : str, optional
            Side of the columns where the ground is placed, either `left` or `right`. The default value is
            ``self.ground_side``.
        pads : list[tuple[float, float]], optional
            Centers of the pads [mm], one for each resistor of a single column. If given, the contacts are routed to
            these positions. By default the position of the pads is computed.
        wire : bool, optional
            If False just the heaters and the signal ports are created, no ground is added. Contacts can be added with
            the ``connect`` method. The default value is True.

        Returns
        -------
        None.

        Raises
        ------
        ValueError if the contacts do not fit in the sample.
        """
        cols = flatten([columns])  # TrenchColumn is iterable, listcast would return its trenches
        if not all(isinstance(col, TrenchColumn) for col in cols):
            logger.error(f'All the input objects must be of type TrenchColumn. Given {[type(col) for col in cols]}.')
            raise ValueError(
                f'All the input objects must be of type TrenchColumn. Given {[type(col) for col in cols]}.'
            )
        if pads is not None and len(cols) != 1:
            logger.error(f'Custom pads can be used with a single column, {len(cols)} were given.')
            raise ValueError(f'Custom pads can be used with a single column, {len(cols)} were given.')
        side = self._check_side(self.ground_side if ground_side is None else ground_side)

        blocks = [self._block(col, side, remove) for col in cols]
        backup = attrs.evolve(self, **{k: list(getattr(self, k)) for k in self._shapes})
        for block in blocks:
            self._heaters.append(block['film'])
            self._trenches.extend(block['trenches'])
            self._ports.extend(block['ports'])

        try:
            if wire:
                self._wire(blocks, pads)
            else:
                self._contacts.extend(stub for block in blocks for stub in self._stubs(block))
            self.check()
        except ValueError:
            # Leave the object as it was before the call
            for k in self._shapes:
                setattr(self, k, getattr(backup, k))
            raise
        logger.debug(f'Added {sum(len(b["ports"]) for b in blocks)} resistors.')

    def connect(
        self,
        start: tuple[float, float],
        stop: tuple[float, float],
        width: float | None = None,
        start_dir: str | None = None,
        stop_dir: str | None = None,
    ) -> geometry.Polygon:
        """Connect two points.

        The function finds the shortest path between two points made of horizontal, vertical and diagonal segments. The
        path avoids the trenches, the obstacles and all the contacts that do not touch the two points. The contacts
        that touch the two points become part of the new contact.

        Parameters
        ----------
        start : tuple[float, float]
            (`x`, `y`) coordinates of the starting point [mm], e.g. one of the signal ports.
        stop : tuple[float, float]
            (`x`, `y`) coordinates of the final point [mm], e.g. the center of a pad.
        width : float, optional
            Width of the contact [mm]. The default value is ``self.lead_width``.
        start_dir : str, optional
            Direction of the path at the starting point, one of `N`, `NE`, `E`, `SE`, `S`, `SW`, `W`, `NW`. By default
            all the directions are allowed.
        stop_dir : str, optional
            Direction of the path at the final point. By default all the directions are allowed.

        Returns
        -------
        geometry.Polygon
            Shape of the new contact.

        Raises
        ------
        ValueError if no path is found.
        """
        w = self.lead_width if width is None else width
        ends = geometry.MultiPoint([start, stop])
        same = [c for c in self._contacts if c.distance(ends) < 1e-6]
        others = [c for c in self._contacts if c.distance(ends) >= 1e-6] + self._grounds + self._marks

        # Search close to the two points first, then in larger areas
        path = None
        for margin in (0.25, 1.0, 4.0):
            path = self._shortest_path(start, stop, w, others, start_dir, stop_dir, margin=margin)
            if path is not None:
                break
        if path is None:
            logger.error(f'No path found between {start} and {stop}.')
            raise ValueError(f'No path found between {start} and {stop}.')
        contact: geometry.Polygon = unary_union([*same, path.buffer(w / 2, cap_style='square', join_style='mitre')])
        self._contacts = [c for c in self._contacts if c.distance(ends) >= 1e-6]
        self._contacts.append(contact)
        logger.debug(f'Connected {start} to {stop}, the path is {path.length:.3f} mm long.')
        return contact

    def add_pad(self, position: tuple[float, float]) -> geometry.Polygon:
        """Add a pad.

        Parameters
        ----------
        position : tuple[float, float]
            (`x`, `y`) coordinates of the center of the pad [mm].

        Returns
        -------
        geometry.Polygon
            Shape of the pad.
        """
        pad = self._pad(*position)
        self._contacts.append(pad)
        return pad

    def add_patch(self, shape: geometry.Polygon, layer: str = 'contact') -> None:
        """Add a custom patch.

        Parameters
        ----------
        shape : geometry.Polygon
            Shape of the patch, coordinates are in [mm].
        layer : str, optional
            Layer of the patch, either `contact`, `ground` or `heater`. The default value is `contact`.

        Returns
        -------
        None.
        """
        layers = {'contact': self._contacts, 'ground': self._grounds, 'heater': self._heaters}
        if layer not in layers:
            logger.error(f'Layer must be one of {list(layers)}. Given {layer}.')
            raise ValueError(f'Layer must be one of {list(layers)}. Given {layer}.')
        if not isinstance(shape, geometry.Polygon) or shape.is_empty or not shape.is_valid:
            logger.error('The patch must be a valid Polygon.')
            raise ValueError('The patch must be a valid Polygon.')
        layers[layer].append(shape)

    def add_obstacle(self, shape: geometry.Polygon) -> None:
        """Add an area that cannot be crossed by the contacts.

        Parameters
        ----------
        shape : geometry.Polygon
            Shape of the obstacle, coordinates are in [mm].

        Returns
        -------
        None.
        """
        self._obstacles.append(shape)

    def check(self) -> None:
        """Check the design.

        The function verifies that different contacts are separated by at least ``self.min_gap``, and that contacts do
        not overlap trenches or obstacles and are inside the sample.

        Returns
        -------
        None.

        Raises
        ------
        ValueError with the position of the first error.
        """
        error = self._first_error(self._contacts + self._grounds + self._marks)
        if error is not None:
            logger.error(error)
            raise ValueError(error)

    # Private interface
    @property
    def _shapes(self) -> list[str]:
        return ['_heaters', '_contacts', '_grounds', '_marks', '_trenches', '_ports']

    @staticmethod
    def _check_side(side: str) -> str:
        if side not in ('left', 'right'):
            logger.error(f'The ground side must be either "left" or "right". Given {side}.')
            raise ValueError(f'The ground side must be either "left" or "right". Given {side}.')
        return side

    def _pad(self, x: float, y: float) -> geometry.Polygon:
        """Shape of a pad centered in (`x`, `y`)."""
        if self.pad_shape is None:
            dx, dy = self.pad_size
            return geometry.box(x - dx / 2, y - dy / 2, x + dx / 2, y + dy / 2)
        xc, yc = geometry.box(*self.pad_shape.bounds).centroid.coords[0]
        return affinity.translate(self.pad_shape, x - xc, y - yc)

    def _pad_box(self) -> tuple[float, float]:
        """Dimensions of the bounding box of a pad."""
        xmin, ymin, xmax, ymax = self._pad(0.0, 0.0).bounds
        return xmax - xmin, ymax - ymin

    def _block(self, column: TrenchColumn, side: str, remove: list[int] | None = None) -> dict[str, Any]:
        """Heater film and signal ports of a trench column.

        The film is a rectangle covering the whole column. It ends before the trenches on the signal side, so that the
        resistors are isolated, and after them on the ground side.

        Parameters
        ----------
        column: TrenchColumn
            Column of trenches.
        side: str
            Side of the ground contact.
        remove: list[int], optional
            List of indices of the resistors to be removed.

        Returns
        -------
        dict
            Film, trenches, signal ports, contacts necks and direction of the signals for the given column.
        """
        if len(column.trench_list) < 2:
            logger.error('At least two trenches are needed to define a heater.')
            raise ValueError('At least two trenches are needed to define a heater.')

        # The laser removes glass also outside the toolpath
        trenches = [t.block.simplify(1e-5).buffer(column.beam_waist) for t in column.trench_list]
        ablated = unary_union(trenches)
        xmin, ymin, xmax, ymax = ablated.bounds

        # Signals point toward the negative x-axis if the ground is on the right
        sgn = -1 if side == 'right' else 1
        xs, xg = (xmin, xmax) if side == 'right' else (xmax, xmin)
        film = geometry.box(
            min(xs - sgn * self.film_inset, xg - sgn * self.film_overhang),
            ymin - self.film_margin,
            max(xs - sgn * self.film_inset, xg - sgn * self.film_overhang),
            ymax + self.film_margin,
        )

        # Bridges are the regions in contact with two trenches. The ends of the column are not considered: the corners
        # of the trenches are round, so all the bridges are connected there.
        tip = max(0.5 * column.round_corner, 0.002)
        glass = geometry.box(xmin + tip, ymin - 1, xmax - tip, ymax + 1).difference(ablated)
        bridges = [
            g
            for g in getattr(glass, 'geoms', [glass])
            if g.area > 1e-6 and sum(g.distance(t) < 1e-6 for t in trenches) >= 2
        ]

        # Follow the center of the bridge from the heater film to the end of the trenches
        x_neck = xs - sgn * np.linspace(self.film_inset + 0.030, 2 * tip, 5)
        ports, necks, centers = [], [], []
        for bridge in bridges:
            centerline, widths = [], []
            for x in x_neck:
                cut = bridge.intersection(geometry.LineString([(x, ymin - 1), (x, ymax + 1)]))
                centerline.append((x, (cut.bounds[1] + cut.bounds[3]) / 2))
                widths.append(cut.bounds[3] - cut.bounds[1])
            y = centerline[-1][1]
            path = geometry.LineString([*centerline, (xs + sgn * self.lead_width, y)])
            necks.append(path.buffer(min(self.neck_width, 0.85 * min(widths)) / 2, cap_style='flat'))
            ports.append((xs + sgn * self.lead_width / 2, y))
            centers.append(y)

        order = [int(i) for i in np.argsort(centers)]
        removed = set() if remove is None else {order[i] for i in listcast(remove)}
        for i in removed:
            film = film.difference(bridges[i].buffer(1.5 * column.beam_waist, join_style='mitre'))
        if isinstance(film, geometry.MultiPolygon):
            film = max(film.geoms, key=lambda g: g.area)
        order = [i for i in order if i not in removed]

        return {
            'film': film,
            'trenches': trenches,
            'ports': [ports[i] for i in order],
            'necks': [necks[i] for i in order],
            'bounds': (xmin, ymin, xmax, ymax),
            'edges': (xs, xg),
            'sgn': sgn,
        }

    def _wire(self, blocks: list[dict[str, Any]], pads: list[tuple[float, float]] | None) -> None:
        """Add contacts, grounds and marks to the given blocks.

        Contacts are drawn as a regular fan-out. If there is no space for it in one or more blocks, the contacts of
        those blocks are routed one by one along the shortest path.

        Parameters
        ----------
        blocks: list[dict[str, Any]]
            Blocks created with the ``_block`` method.
        pads: list[tuple[float, float]], optional
            Position of the pads for a single block.

        Returns
        -------
        None.
        """
        for block in blocks:
            block['pads'] = self._pad_positions(block, self.pad_pitch) if pads is None else self._sort_pads(block, pads)
            block['ground'] = self._ground(block, self.pad_pitch)
            block['marks'] = self._corner_marks(block) if self.corner_marks else []

        # Pads and grounds have a fixed position, if they do not fit neither will the contacts
        fixed = self._contacts + self._grounds + self._marks
        error = self._first_error(fixed + self._frame(blocks))
        if error is not None:
            if pads is None:
                error += f' {self._suggest_pitch(blocks, fixed)}'
            logger.error(error)
            raise ValueError(error)

        self._grounds.extend(b['ground'] for b in blocks)
        self._marks.extend(m for b in blocks for m in b['marks'])
        fixed = self._contacts + self._grounds + self._marks

        # Regular fan-out, use the largest distance between the bends that fits in the available space
        if pads is None:
            pitch = min((self._port_pitch(b) for b in blocks), default=0.0)
            steps = [k * pitch for k in (2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5)]
            for step in steps if self.fan_step is None else [self.fan_step]:
                fans = [self._fan(b, step) for b in blocks]
                if all(fans) and self._first_error(fixed + flatten(fans)) is None:
                    logger.debug(f'The distance between the bends of the contacts is {step} mm.')
                    self._contacts.extend(flatten(fans))
                    return None

            # Keep the fan-out in the blocks where it fits
            for block in blocks:
                other = [self._pad(*p) for b in blocks if b is not block for p in b['pads']]
                for step in steps if self.fan_step is None else [self.fan_step]:
                    fan = self._fan(block, step)
                    if fan and self._first_error(self._contacts + self._grounds + self._marks + other + fan) is None:
                        self._contacts.extend(fan)
                        block['done'] = True
                        break

        blocks = [b for b in blocks if not b.get('done')]
        logger.debug(f'Fan-out not possible in {len(blocks)} blocks, search for the shortest paths.')
        self._route(blocks)

    def _route(self, blocks: list[dict[str, Any]]) -> None:
        """Connect the ports of the blocks to their pads along the shortest path.

        The contacts are sorted from the closest to the farthest pad, in this way the paths never cross each other.
        """
        links = [(b, port, pad) for b in blocks for port, pad in zip(b['ports'], b['pads'])]
        self._contacts.extend(stub for b in blocks for stub in self._stubs(b))
        self._contacts.extend(self._pad(*pad) for _, _, pad in links)

        links.sort(key=lambda link: abs(link[2][0] - link[0]['edges'][0]))
        for block, port, pad in links:
            self.connect(
                port,
                pad,
                start_dir='W' if block['sgn'] < 0 else 'E',
                stop_dir='N' if pad[1] > port[1] else 'S',
            )

    def _stubs(self, block: dict[str, Any]) -> list[geometry.Polygon]:
        """Short contacts between the resistors and the ports of a block."""
        r = self.lead_width / 2
        return [
            unary_union([neck, geometry.box(x - r, y - r, x + r, y + r)])
            for neck, (x, y) in zip(block['necks'], block['ports'])
        ]

    @staticmethod
    def _port_pitch(block: dict[str, Any]) -> float:
        """Minimum distance between the ports of a block."""
        y = [p[1] for p in block['ports']]
        return float(np.min(np.diff(y))) if len(y) > 1 else 0.080

    def _offset(self) -> float:
        """Distance between the end of the trenches and the first pad."""
        return 4 * self.lead_width

    def _pad_positions(self, block: dict[str, Any], pitch: float) -> list[tuple[float, float]]:
        """Position of the pads, sorted as the ports of the block.

        The outermost ports are connected to the pads closest to the column.
        """
        n = len(block['ports'])
        n_down = n // 2
        ypad = self.pad_margin + self._pad_box()[1] / 2
        x = [block['edges'][0] + block['sgn'] * (self._offset() + k * pitch) for k in range(n)]
        bottom = [(x[k], ypad) for k in range(n_down)]
        top = [(x[k], self.samplesize[1] - ypad) for k in range(n - n_down)]
        return bottom + top[::-1]

    def _sort_pads(self, block: dict[str, Any], pads: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Assign custom pads to the ports of the block without crossings."""
        if len(pads) != len(block['ports']):
            logger.error(f'{len(block["ports"])} pads are needed, {len(pads)} were given.')
            raise ValueError(f'{len(block["ports"])} pads are needed, {len(pads)} were given.')
        yc = (block['bounds'][1] + block['bounds'][3]) / 2
        # Pads from the ground side to the signal side
        srt = sorted(((float(x), float(y)) for x, y in pads), key=lambda p: block['sgn'] * p[0])
        return [p for p in srt if p[1] < yc] + [p for p in srt if p[1] >= yc][::-1]

    def _ground(self, block: dict[str, Any], pitch: float) -> geometry.Polygon:
        """Ground contact.

        The ground is connected to one side of the column. The two arms are bent above and below the column, so that
        they are next to the first pad, and reach the edges of the sample.
        """
        (xs, xg), sgn, w = block['edges'], block['sgn'], self.ground_width
        pad = self._pad_box()[0]
        x_arm = xs + sgn * (self._offset() - pad / 2 - max(self.min_gap, pitch - pad) - w / 2)
        x_col = xg - sgn * (self.clearance + w / 2)
        shift = self.film_margin + self.min_gap + w / 2 * math.tan(math.pi / 8)
        y0, y1 = block['bounds'][1] - shift, block['bounds'][3] + shift
        dy = abs(x_col - x_arm)
        path = geometry.LineString(
            [
                (x_arm, self.pad_margin),
                (x_arm, y0 - dy),
                (x_col, y0),
                (x_col, y1),
                (x_arm, y1 + dy),
                (x_arm, self.samplesize[1] - self.pad_margin),
            ]
        )
        if y0 - dy < self.pad_margin or y1 + dy > self.samplesize[1] - self.pad_margin:
            logger.error('The sample is too small to place the ground contact.')
            raise ValueError('The sample is too small to place the ground contact.')
        return path.buffer(w / 2, cap_style='flat', join_style='mitre')

    def _corner_marks(self, block: dict[str, Any]) -> list[geometry.Polygon]:
        """L-shaped marks, their sides are aligned with the corners of the column on the signal side."""
        xs, sgn = block['edges'][0], block['sgn']
        _, ymin, _, ymax = block['bounds']
        size, w = 0.100, 0.020
        shift = self.film_margin + self.min_gap
        marks = []
        for y, s in ((ymin, -1), (ymax, 1)):
            points = [(0, 0), (size, 0), (size, w), (w, w), (w, size), (0, size)]
            marks.append(geometry.Polygon([(xs - sgn * dx, y + s * (shift + dy)) for dx, dy in points]))
        return marks

    def _fan(self, block: dict[str, Any], step: float) -> list[geometry.Polygon]:
        """Regular fan-out of the contacts.

        All the contacts are horizontal close to the trenches, then are bent by 45 degrees and finally go straight to
        the center of the pads. The length of the horizontal segments increases by ``step`` from a contact to the next.

        Returns
        -------
        list[geometry.Polygon]
            Contacts of the block. The list is empty if the pads cannot be reached.
        """
        xs, sgn = block['edges'][0], block['sgn']
        n = len(block['ports'])
        n_down = n // 2
        half_pad = self._pad_box()[1] / 2
        gap = self.pad_pitch - self.trunk_width
        trunk = self.trunk_width if gap >= self.min_gap else self.lead_width

        contacts = []
        for i, ((x, y), neck, (xp, yp)) in enumerate(zip(block['ports'], block['necks'], block['pads'])):
            k, s = (i, -1) if i < n_down else (n - 1 - i, 1)
            x_bend = xs + sgn * (1.5 * self.lead_width + k * step)
            dy = sgn * (xp - x_bend)
            y_bend = y + s * dy
            if dy < self.lead_width or s * (yp - y_bend) < half_pad + 2 * trunk:
                return []
            lead = geometry.LineString([(x, y), (x_bend, y), (xp, y_bend), (xp, yp)])
            taper = geometry.Polygon(
                [
                    (xp - self.lead_width / 2, y_bend + s * trunk / 2),
                    (xp + self.lead_width / 2, y_bend + s * trunk / 2),
                    (xp + trunk / 2, y_bend + s * 1.5 * trunk),
                    (xp + trunk / 2, yp),
                    (xp - trunk / 2, yp),
                    (xp - trunk / 2, y_bend + s * 1.5 * trunk),
                ]
            )
            lead = lead.buffer(self.lead_width / 2, cap_style='flat', join_style='mitre')
            contacts.append(unary_union([neck, lead, taper, self._pad(xp, yp)]))
        return contacts

    def _frame(self, blocks: list[dict[str, Any]]) -> list[geometry.Polygon]:
        """Shapes of the blocks whose position does not depend on the contacts."""
        shapes = [self._pad(*p) for b in blocks for p in b['pads']]
        return shapes + [b['ground'] for b in blocks] + [m for b in blocks for m in b['marks']]

    def _suggest_pitch(self, blocks: list[dict[str, Any]], fixed: list[geometry.Polygon]) -> str:
        """Find the largest pad pitch that fits in the available space."""
        low = self._pad_box()[0] + self.min_gap
        for pitch in np.arange(math.floor(self.pad_pitch * 1e3) - 1, math.ceil(low * 1e3) - 1, -1) / 1e3:
            try:
                trial = [{**b, 'pads': self._pad_positions(b, pitch), 'ground': self._ground(b, pitch)} for b in blocks]
            except ValueError:
                continue
            if self._first_error(fixed + self._frame(trial)) is None:
                return f'The largest pad pitch that fits is {pitch:.3f} mm.'
        return 'Pads do not fit with any pitch, use smaller pads or increase the distance between the columns.'

    def _first_error(self, shapes: list[geometry.Polygon]) -> str | None:
        """Description of the first error found in a list of contacts, None if there are no errors."""
        if not shapes:
            return None
        tree = shapely.STRtree(shapes)

        # Distance between contacts
        i, j = tree.query(shapes, predicate='dwithin', distance=self.min_gap - 1e-6)
        for a, b in zip(i[i < j], j[i < j]):
            p, _ = nearest_points(shapes[a], shapes[b])
            gap = shapes[a].distance(shapes[b])
            return (
                f'Two contacts are {gap * 1e3:.1f} um apart at ({p.x:.3f}, {p.y:.3f}), '
                f'the minimum gap is {self.min_gap * 1e3:.1f} um.'
            )

        # Overlap with trenches and obstacles
        for name, areas in (('a trench', self._trenches), ('an obstacle', self._obstacles)):
            if not areas:
                continue
            i, j = tree.query(areas, predicate='intersects')
            for a, b in zip(i, j):
                overlap = areas[a].intersection(shapes[b])
                if overlap.area > 1e-8:
                    p = overlap.representative_point()
                    return f'A contact overlaps {name} at ({p.x:.3f}, {p.y:.3f}).'

        # Borders of the sample
        sample = geometry.box(0, 0, *self.samplesize).buffer(1e-6)
        for shape in shapes:
            if not sample.contains(shape):
                p = shape.difference(sample).representative_point()
                return f'A contact is outside the sample at ({p.x:.3f}, {p.y:.3f}).'
        return None

    def _shortest_path(
        self,
        start: tuple[float, float],
        stop: tuple[float, float],
        width: float,
        contacts: list[geometry.Polygon],
        start_dir: str | None = None,
        stop_dir: str | None = None,
        margin: float = 0.25,
    ) -> geometry.LineString | None:
        """Shortest octilinear path between two points.

        The path is computed on a grid. Each node of the graph represents a grid point and the direction used to reach
        it, in this way it is possible to forbid sharp corners and to prefer paths with few bends.

        Parameters
        ----------
        start: tuple[float, float]
            Starting point.
        stop: tuple[float, float]
            Final point.
        width: float
            Width of the contact.
        contacts: list[geometry.Polygon]
            List of contacts that cannot be touched.
        start_dir: str, optional
            Direction of the path at the starting point.
        stop_dir: str, optional
            Direction of the path at the final point.
        margin: float, optional
            Size of the search area around the two points, relative to their distance. The default value is 0.25.

        Returns
        -------
        geometry.LineString
            Centerline of the path, None if no path is found.
        """
        for direction in (start_dir, stop_dir):
            if direction is not None and direction not in COMPASS:
                logger.error(f'Direction must be one of {list(COMPASS)}. Given {direction}.')
                raise ValueError(f'Direction must be one of {list(COMPASS)}. Given {direction}.')

        # The grid contains the starting point and covers the area around the two points
        xy = np.array([start, stop], dtype=np.float64)
        border = max(1.0, margin * float(np.ptp(xy, axis=0).max()))
        lower = np.maximum(xy.min(axis=0) - border, width / 2)
        upper = np.minimum(xy.max(axis=0) + border, np.array(self.samplesize) - width / 2)
        res = max(self.min_gap, float((upper - lower).max()) / 400)
        n_low = np.maximum(np.floor((xy[0] - lower) / res), 0).astype(int)
        nx, ny = (np.maximum(np.floor((upper - xy[0]) / res), 0).astype(int) + n_low + 1).tolist()
        origin = xy[0] - n_low * res

        # Points in the middle of the grid edges are checked as well, so the obstacles are never crossed
        reach = width / 2 + self.min_gap
        area = geometry.box(*lower, *upper).buffer(2 * reach)
        near = [s for s in contacts if s.intersects(area)]
        solid = [s for s in self._trenches + self._obstacles if s.intersects(area)]
        extra = reach - math.sqrt(max(reach**2 - res**2 / 8, 0.0))
        gx, gy = np.meshgrid(np.arange(2 * nx - 1), np.arange(2 * ny - 1), indexing='ij')
        px, py = origin[0] + gx * res / 2, origin[1] + gy * res / 2
        blocked = np.zeros(gx.shape, dtype=bool)
        if near:
            forbidden = unary_union([s.buffer(reach + extra) for s in near])
            shapely.prepare(forbidden)
            blocked |= shapely.contains_xy(forbidden, px, py)
        if solid:
            forbidden = unary_union([s.buffer(width / 2 + self.clearance) for s in solid])
            shapely.prepare(forbidden)
            blocked |= shapely.contains_xy(forbidden, px, py)

        # Build the graph
        ix, iy = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'))
        rows, cols, costs = [], [], []
        for d_out, (dx, dy) in enumerate(DIRECTIONS):
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            ok[ok] = ~(blocked[2 * ix[ok] + dx, 2 * iy[ok] + dy] | blocked[2 * jx[ok], 2 * jy[ok]])
            a, b = ix[ok] * ny + iy[ok], jx[ok] * ny + jy[ok]
            for turn in (-1, 0, 1):
                rows.append(8 * a + (d_out - turn) % 8)
                cols.append(8 * b + d_out)
                costs.append(np.full(len(a), res * math.hypot(dx, dy) + 2 * res * abs(turn)))
        n = 8 * nx * ny
        graph = csr_matrix(
            (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        )

        # If the initial direction is given, the first step is straight
        first_xy = n_low if start_dir is None else n_low + DIRECTIONS[COMPASS[start_dir]]
        if np.any(first_xy < 0) or np.any(first_xy >= (nx, ny)):
            logger.error(f'The path from {start} goes outside the sample.')
            raise ValueError(f'The path from {start} goes outside the sample.')
        first = 8 * (first_xy[0] * ny + first_xy[1])
        kx, ky = np.clip(np.rint((xy[1] - origin) / res), 0, [nx - 1, ny - 1]).astype(int)
        last = 8 * (kx * ny + ky)
        sources = [first + d for d in (range(8) if start_dir is None else [COMPASS[start_dir]])]
        targets = np.array([last + d for d in (range(8) if stop_dir is None else [COMPASS[stop_dir]])])
        dist, prev, _ = dijkstra(graph, indices=sources, return_predecessors=True, min_only=True)
        node = int(targets[np.argmin(dist[targets])])
        if not np.isfinite(dist[node]):
            return None

        # Walk back to the starting point and keep just the corners
        nodes = [node]
        while prev[node] >= 0:
            node = int(prev[node])
            nodes.append(node)
        grid = np.array([(m // 8 // ny, m // 8 % ny) for m in nodes[::-1]])
        if start_dir is not None:
            grid = np.vstack([n_low, grid])
        legs = np.diff(grid, axis=0)
        keep = np.r_[True, np.any(legs[1:] != legs[:-1], axis=1), True] if len(legs) else np.array([True])
        points = origin + grid[keep] * res
        return geometry.LineString(self._snap_end(points, xy[1]))

    @staticmethod
    def _snap_end(points: nparray, stop: nparray) -> nparray:
        """Move the last segment of a path so that it ends in a given point, without changing its direction."""
        if len(points) < 2:
            return np.array([points[0], stop])
        last = (points[-1] - points[-2]) / np.linalg.norm(points[-1] - points[-2])
        normal = np.array([-last[1], last[0]])
        shift = float(np.dot(stop - points[-1], normal))
        if len(points) == 2:
            if abs(shift) < 1e-9:
                return np.array([points[0], stop])
            # Straight path, add a small bend in the middle
            mid = (points[0] + points[1]) / 2
            return np.array([points[0], mid, mid + abs(shift) * last + shift * normal, stop])
        before = points[-2] - points[-3]
        points[-2] = points[-2] + before * shift / float(np.dot(before, normal))
        points[-1] = stop
        return points


def main() -> None:
    """The main function of the script."""
    from addict import Dict as ddict

    from femto.curves import sin
    from femto.device import Device
    from femto.marker import Marker
    from femto.patch import PatchLayer  # Device does not recognize the class defined in __main__
    from femto.waveguide import Waveguide

    # Data
    param_wg = ddict(speed=20, radius=15, pitch=0.080, int_dist=0.007, arm_length=1.5, samplesize=(40, 15))
    param_tc = ddict(length=1.0, y_min=7.12, y_max=7.12 + 8 * param_wg['pitch'])
    param_pl = ddict(samplesize=(40, 15), pad_pitch=0.500, pad_size=(0.350, 2.0))
    param_mk = ddict(scan=1, speed=2, speed_pos=5, speed_closed=5, depth=0.0)
    param_gc = ddict(filename='heaters.pgm', laser='PHAROS', samplesize=(40, 15))

    # Waveguides
    x_c: list[float] = []
    mzis = [Waveguide(**param_wg) for _ in range(8)]
    for i, wg in enumerate(mzis):
        x_c = []
        wg.start([-2, 7.16 + i * wg.pitch, 0.035])
        wg.linear([5, 0, 0])
        for _ in range(4):
            x_0 = wg.lastx
            wg.mzi(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
            x_c.append((x_0 + wg.lastx) / 2)
        wg.linear([42, None, None], mode='ABS')
        wg.end()

    # Trenches
    columns = [TrenchColumn(x_center=x, **param_tc) for x in x_c]
    for col in columns:
        col.dig_from_waveguide(mzis)

    # Heaters, contacts and pads
    pl = PatchLayer(**param_pl)
    pl.heat_from_trenches(columns)

    # Markers for the alignment of the masks
    cross = Marker(**param_mk)
    cross.alignment([1.0, 1.0])
    vernier = Marker(**param_mk)
    vernier.vernier([1.0, 2.0])

    # Export
    chip = Device(**param_gc)
    for wg in mzis:
        chip.add(wg)
    for col in columns:
        chip.add(col)
    for mk in (cross, vernier):
        chip.add(mk)
    chip.add(pl)
    chip.plot2d(show=False)
    chip.save('heaters.html')
    chip.gds()


if __name__ == '__main__':
    main()
