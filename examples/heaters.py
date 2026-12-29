#!/usr/bin/env python3
"""
Heaters Example: photolithography masks for two universal photonic processors (8 and 20 modes).

This example demonstrates:
- Defining heaters, contacts and pads from the isolation trenches
- Using an independent ground for each trench column
- Placing the ground on different sides of the columns
- Designing custom pads
- Adding markers for the alignment of the masks
- Exporting a GDS file using Device.gds()
"""

from __future__ import annotations

import numpy as np
from femto.device import Device
from femto.marker import Marker
from femto.patch import PatchLayer
from femto.trench import TrenchColumn

# =============================================================================
# SAMPLE DIMENSIONS
# =============================================================================
SAMPLE_X: float = 87.0
SAMPLE_Y: float = 15.0

# =============================================================================
# TRENCH PARAMETERS
# =============================================================================
PITCH: float = 0.080
PARAM_TC = dict(length=1.0, bridge=0.026, beam_waist=0.004, round_corner=0.010)

# =============================================================================
# MARKER PARAMETERS
# =============================================================================
PARAM_MK = dict(scan=1, speed=2, speed_pos=5, speed_closed=5, depth=0.0)

# =============================================================================
# HEATERS PARAMETERS
# =============================================================================
# Short and wide pads, 8 modes
PARAM_PL_8 = dict(samplesize=(SAMPLE_X, SAMPLE_Y), pad_pitch=0.700, pad_size=(0.500, 1.500))

# Long and narrow pads, 20 modes
PARAM_PL_20 = dict(samplesize=(SAMPLE_X, SAMPLE_Y), pad_pitch=0.270, pad_size=(0.170, 3.500))


def trench_column(x_center: float, modes: int) -> TrenchColumn:
    """Column of trenches around a given number of straight waveguides, centered in the sample."""
    y = SAMPLE_Y / 2 + PITCH * (np.arange(modes) - (modes - 1) / 2)
    col = TrenchColumn(x_center=x_center, y_min=y[0] - PITCH / 2, y_max=y[-1] + PITCH / 2, **PARAM_TC)
    col.dig_from_array([np.array([[x_center - 2, yi], [x_center + 2, yi]]) for yi in y])
    return col


def markers() -> list[Marker]:
    """Alignment markers in the corners of the sample."""
    mks = []
    for x in (1.0, SAMPLE_X - 1.0):
        for y in (1.0, SAMPLE_Y - 1.0):
            mk = Marker(**PARAM_MK)
            mk.alignment([x, y])
            mks.append(mk)
    for axis, y in (('x', 2.0), ('y', 3.5)):
        mk = Marker(**PARAM_MK)
        mk.vernier([1.0, y], axis=axis)
        mks.append(mk)
    return mks


def processor_8_modes() -> Device:
    """16 columns of heaters, 8 and 6 modes. The ground is always on the right."""
    columns = [
        trench_column(x_center=x, modes=modes)
        for x, modes in zip(SAMPLE_X / 2 + 4.3 * (np.arange(16) - 7.2), [8, 8, 6, 6] * 4)
    ]
    pl = PatchLayer(**PARAM_PL_8)
    pl.heat_from_trenches(columns)

    chip = Device(filename='UPP_8.pgm', laser='PHAROS', samplesize=(SAMPLE_X, SAMPLE_Y))
    chip.add(markers(), layer='markers')
    chip.add(columns, layer='trenches')
    chip.add(pl, layer='heaters')
    return chip


def processor_20_modes() -> Device:
    """20 columns of heaters, 20 modes. The second half of the chip is the mirror image of the first one."""
    columns = [trench_column(x_center=SAMPLE_X / 2 + 3.8 * (i - 9.5), modes=20) for i in range(20)]
    pl = PatchLayer(**PARAM_PL_20)
    pl.heat_from_trenches(columns[:10], ground_side='right')
    pl.heat_from_trenches(columns[10:], ground_side='left')

    chip = Device(filename='UPP_20.pgm', laser='PHAROS', samplesize=(SAMPLE_X, SAMPLE_Y))
    chip.add(markers(), layer='markers')
    chip.add(columns, layer='trenches')
    chip.add(pl, layer='heaters')
    return chip


# =============================================================================
# PLOTTING & GDS EXPORT
# =============================================================================
if __name__ == '__main__':
    for processor in (processor_8_modes(), processor_20_modes()):
        # Optional: plot the chip, seen from the bottom and without markers
        # processor.off('markers')
        # processor.plot2d(view='bottom')
        # processor.on('markers')

        # Generate UPP_8.gds and UPP_20.gds
        processor.gds()

    print('Done! GDS files generated.')
