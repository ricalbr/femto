#!/usr/bin/env python3
"""
MZI with Trenches Example: Complete circuit with waveguides, markers, and isolation trenches.

This example demonstrates:
- Organizing components using layers
- Creating isolation trenches from waveguide layouts
- Adding alignment markers and text labels
- Generating G-Code for all layers using Device.pgm()
- Exporting fabrication spreadsheet
"""

from __future__ import annotations

from femto.curves import sin
from femto.device import Device
from femto.device import Layer
from femto.marker import Marker
from femto.trench import TrenchColumn
from femto.waveguide import Waveguide

# =============================================================================
# SAMPLE DIMENSIONS
# =============================================================================
SAMPLE_X: float = 25.0
SAMPLE_Y: float = 10.0

# =============================================================================
# WAVEGUIDE PARAMETERS
# =============================================================================
PARAM_WG = dict(
    scan=6,
    speed=20,
    depth=0.035,
    radius=15,
    pitch=0.080,
    pitch_fa=0.127,
    int_dist=0.007,
    int_length=0.0,
    arm_length=0.0,
    lsafe=3,
    x_init=-2.0,
    y_init=5.0,
    z_init=0.035,
    samplesize=(SAMPLE_X, SAMPLE_Y),
)

# =============================================================================
# MARKER PARAMETERS
# =============================================================================
PARAM_MK = dict(
    scan=1,
    speed=4,
    depth=0.001,
    speed_pos=5,
    speed_closed=5,
    lx=1,
    ly=0.05,
)

# =============================================================================
# TRENCH PARAMETERS
# =============================================================================
PARAM_TC = dict(
    n_pillars=3,
    length=1.0,
    nboxz=4,
    deltaz=0.0015,
    h_box=0.075,
    base_folder='',
    speed_wall=4.0,
    speed_floor=4.0,
    round_corner=0.010,
    beam_waist=0.004,
)

# =============================================================================
# G-CODE PARAMETERS
# =============================================================================
PARAM_GC = dict(
    filename='MZI_with_trenches.pgm',
    laser='pharos',
    samplesize=(SAMPLE_X, SAMPLE_Y),
    rotation_angle=1.0,
    minimal_gcode=True,
)


# =============================================================================
# CREATE DEVICE
# =============================================================================
circ = Device(**PARAM_GC)

# -----------------------------------------------------------------------------
# LAYER: Waveguides & Markers
# -----------------------------------------------------------------------------
wgs = Layer(name='waveguides-markers')

# -- Straight waveguide (reference) --
wg = Waveguide(**PARAM_WG)
sample_x = SAMPLE_X
wg.start().linear([sample_x + 4, 0.0, 0.0], mode='INC').end()
wgs.add(wg)

# -- MZI Array --
delta_x = wg.dx_bend
l_x = (sample_x + 4 - delta_x * 4) / 2

for i in range(6):
    wg = Waveguide(**PARAM_WG)
    wg.start([wg.x_init, wg.y_init + (i + 1) * wg.pitch, wg.z_init])
    wg.linear([l_x, 0, 0])
    wg.mzi(dy=(-1) ** i * wg.dy_bend, dz=0, fx=sin)
    x_end = wg.x_end if wg.x_end is not None else wg.samplesize[0] + wg.lsafe
    wg.linear([x_end, wg.lasty, wg.lastz], mode='ABS')
    wg.end()
    wgs.add(wg)

# -- Alignment Marker --
mk = Marker(**PARAM_MK)
sample_x_gc = SAMPLE_X
mk.cross([sample_x_gc / 2, 4.0])
wgs.add(mk)

# Add waveguides layer to device
circ.add(wgs)

# -----------------------------------------------------------------------------
# LAYER: Trenches
# -----------------------------------------------------------------------------
tcs = Layer(name='trench-layer')

# Define trench column spanning the waveguide array
sample_x_gc = SAMPLE_X
xc = sample_x_gc / 2
# Use the last waveguide's y_init and pitch for bounds
ymin = wg.y_init
ymax = wg.y_init + 6 * wg.pitch

col = TrenchColumn(x_center=xc, y_min=ymin, y_max=ymax, **PARAM_TC)
col.dig_from_waveguide(wgs.objects[Waveguide])
tcs.add(col)

# Add trench layer to device
circ.add(tcs)


# =============================================================================
# PLOTTING & G-CODE EXPORT
# =============================================================================

# Plot 3D view of all layers
# circ.plot3d()

# Generate G-Code for all the active layers (creates separate .pgm files per layer)
# - WAVEGUIDES-MARKERS_WG.pgm
# - WAVEGUIDES-MARKERS_MK.pgm
# - TRENCH-LAYER_TR.pgm
circ.pgm()

# Optional: Generate fabrication spreadsheet
# circ.xlsx(metadata={
#     'laboratory': 'CAPABLE',
#     'samplename': 'MZI_trench',
#     'material': 'Cornings Eagle-XG',
#     'facet': 'Bottom',
#     'thickness': '1 mm',
#     'lasername': PARAM_GC['laser'],
#     'wavelength': '1030 nm',
#     'duration': '180 fs',
#     'reprate': '1 MHz',
#     'attenuator': '15 %',
#     'preset': '1',
#     'objective': '20X WI',
# })

print('Done! G-Code files generated for all layers.')
