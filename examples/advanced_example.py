#!/usr/bin/env python3
"""
Advanced Example: Nasu waveguides, custom curves, 3D bridges, and markers.

This example demonstrates:
- Nasu waveguides for mode-size conversion
- Custom spline curves with derivative control
- 3D waveguide bridges (crossings)
- Marker text and ablation patterns
- Layers for complex circuits
"""

from __future__ import annotations

import numpy as np
from femto.curves import sin
from femto.curves import spline
from femto.curves import spline_bridge
from femto.device import Device
from femto.device import Layer
from femto.marker import Marker
from femto.waveguide import NasuWaveguide
from femto.waveguide import Waveguide

# =============================================================================
# SAMPLE DIMENSIONS
# =============================================================================
SAMPLE_X: float = 30.0
SAMPLE_Y: float = 15.0

# =============================================================================
# PARAMETERS
# =============================================================================
PARAM_WG = dict(
    scan=6,
    speed=20,
    depth=0.035,
    radius=25,
    pitch=0.080,
    pitch_fa=0.127,
    int_dist=0.007,
    int_length=0.0,
    arm_length=2.0,
    lsafe=3,
    x_init=-2.0,
    y_init=0.0,
    z_init=0.035,
    samplesize=(SAMPLE_X, SAMPLE_Y),
)

PARAM_NWG = {**PARAM_WG, 'adj_scan': 5, 'adj_scan_shift': (0, 0.0004, 0)}

PARAM_MK = dict(
    scan=1,
    speed=4,
    depth=0.001,
    speed_pos=5,
    speed_closed=5,
    lx=1,
    ly=0.05,
)

PARAM_GC = dict(
    filename='advanced_circuit.pgm',
    laser='PHAROS',
    samplesize=(SAMPLE_X, SAMPLE_Y),
    rotation_angle=0.0,
    minimal_gcode=True,
)


# =============================================================================
# CREATE DEVICE WITH LAYERS
# =============================================================================
circuit = Device(**PARAM_GC)

# Layers for organization
waveguides_layer = Layer(name='waveguides')
nasu_layer = Layer(name='nasu_waveguides')
markers_layer = Layer(name='markers')


# =============================================================================
# STANDARD WAVEGUIDES
# =============================================================================
# Reference straight waveguide
wg = Waveguide(**PARAM_WG)
wg.start([-2, 1, 0.035])
wg.linear([SAMPLE_X + 2, 1, 0.035], mode='ABS')
wg.end()
waveguides_layer.add(wg)

# MZI with custom arm length
for i in range(4):
    wg = Waveguide(**PARAM_WG)
    wg.start([-2, 3 + i * 0.1, 0.035])
    wg.linear([5, 0, 0], mode='INC')
    wg.mzi(dy=(-1) ** i * wg.dy_bend, dz=0, arm_length=2.0, fx=sin)
    wg.linear([SAMPLE_X + 2, wg.lasty, wg.lastz], mode='ABS')
    wg.end()
    waveguides_layer.add(wg)


# =============================================================================
# NASU WAVEGUIDES (for fan-in/fan-out)
# =============================================================================
# Nasu waveguides have adjacent scans for mode-size conversion
nwg = NasuWaveguide(**PARAM_NWG)
nwg.start([-2, 8, 0.035])
nwg.linear([5, 0, 0], mode='INC')

# Fan-out section (pitch changes from 0.08 to 0.127)
nwg.bend(dy=nwg.pitch_fa - nwg.pitch, dz=0, fx=spline, disp_x=3.0)
nwg.linear([5, 0, 0], mode='INC')

# MZI with Nasu waveguide
nwg.mzi(dy=nwg.dy_bend, dz=0, arm_length=2.0, fx=sin)

# Fan-in section
nwg.bend(dy=-(nwg.pitch_fa - nwg.pitch), dz=0, fx=spline, disp_x=3.0)
nwg.linear([SAMPLE_X + 2, nwg.lasty, nwg.lastz], mode='ABS')
nwg.end()
nasu_layer.add(nwg)


# =============================================================================
# CUSTOM SPLINE CURVES
# =============================================================================
# Spline with zero derivatives at endpoints (smooth connection to straights)
wg = Waveguide(**PARAM_WG)
wg.start([-2, 11, 0.035])
wg.linear([3, 0, 0], mode='INC')

# Custom S-bend with controlled derivatives
wg.bend(
    disp_x=4.0,
    dy=0.08,
    dz=0,
    fx=spline,
    y_derivatives=((0.0, 0.0), (0.0, 0.0)),  # Zero slope at ends
)
wg.linear([5, 0, 0], mode='INC')

# Another custom bend
wg.bend(
    disp_x=4.0,
    dy=-0.08,
    dz=0,
    fx=spline,
    y_derivatives=((0.0, 0.0), (0.0, 0.0)),
)
wg.linear([SAMPLE_X + 2, wg.lasty, wg.lastz], mode='ABS')
wg.end()
waveguides_layer.add(wg)


# =============================================================================
# 3D BRIDGE (Waveguide Crossing)
# =============================================================================
# spline_bridge creates a symmetric up-and-down bridge for crossing
wg = Waveguide(**PARAM_WG)
wg.start([-2, 12.5, 0.035])
wg.linear([10, 0, 0], mode='INC')

# 3D bridge: goes up 30µm over 10mm, then back down
wg.bend(disp_x=10.0, dy=0, dz=0.03, fx=spline_bridge)

wg.linear([SAMPLE_X + 2, wg.lasty, wg.lastz], mode='ABS')
wg.end()
waveguides_layer.add(wg)


# =============================================================================
# MARKERS
# =============================================================================
# Cross alignment markers (need separate Marker instances)
mk1 = Marker(**PARAM_MK)
mk1.cross([SAMPLE_X / 2, 1], lx=1.0, ly=0.1)
markers_layer.add(mk1)

mk2 = Marker(**PARAM_MK)
mk2.cross([SAMPLE_X / 2, 8], lx=1.0, ly=0.1)
markers_layer.add(mk2)

# Ruler with ticks every 0.5mm
mk3 = Marker(**PARAM_MK)
mk3.ruler(y_ticks=np.arange(0, 10, 0.5), lx=0.5, lx2=0.3, x_init=-1.5)
markers_layer.add(mk3)

# Text label
mk4 = Marker(**PARAM_MK)
mk4.text('ADV_01', origin=[SAMPLE_X / 2, 13], height=0.3, font='stencil')
markers_layer.add(mk4)


# =============================================================================
# ADD CELLS TO DEVICE
# =============================================================================
circuit.add(waveguides_layer)
circuit.add(nasu_layer)
circuit.add(markers_layer)


# =============================================================================
# PLOTTING
# =============================================================================
circuit.plot2d()
circuit.plot3d()


# =============================================================================
# G-CODE EXPORT
# =============================================================================
# Generates separate .pgm files for each cell:
# - WAVEGUIDES_WG.pgm
# - NASU_WAVEGUIDES_NWG.pgm
# - MARKERS_MK.pgm
circuit.pgm()

# Optional: Generate fabrication spreadsheet
# circuit.xlsx(metadata={
#     'laboratory': 'CAPABLE',
#     'samplename': 'advanced_circuit',
#     'material': 'Cornings Eagle-XG',
#     'lasername': PARAM_GC['laser'],
# })

print('Done! Advanced circuit G-Code generated.')
