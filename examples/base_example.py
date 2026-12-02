#!/usr/bin/env python3
"""
Basic example: Simple MZI array with straight waveguides.

This example demonstrates the fundamental workflow:
1. Define waveguide parameters
2. Create waveguides (straight + MZIs)
3. Create a Device and add waveguides
4. Plot the circuit
5. Export G-Code using PGMCompiler
"""

from __future__ import annotations

from femto.curves import sin
from femto.device import Device
from femto.pgmcompiler import PGMCompiler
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
    scan=4,              # Number of scans (multiscan)
    speed=7.5,           # Writing speed [mm/s]
    depth=0.050,         # Focal depth [mm]
    radius=25,           # Bend radius [mm]
    pitch=0.080,         # Waveguide pitch [mm]
    pitch_fa=0.127,      # Fan-in/fan-out pitch [mm]
    int_dist=0.007,      # Coupler interaction distance [mm]
    int_length=0.0,      # Coupler interaction length [mm]
    arm_length=1.5,      # MZI arm length [mm]
    lsafe=2.0,           # Safe distance from facet [mm]
    x_init=-2.0,         # Initial x position [mm]
    y_init=0.0,          # Initial y position [mm]
    z_init=0.050,        # Initial z position [mm]
    samplesize=(SAMPLE_X, SAMPLE_Y),
)

# =============================================================================
# G-CODE PARAMETERS
# =============================================================================
PARAM_GC = dict(
    filename='MZIs_basic.pgm',
    laser='PHAROS',
    samplesize=(SAMPLE_X, SAMPLE_Y),
    rotation_angle=0.0,
    minimal_gcode=True,
)


# =============================================================================
# WAVEGUIDES
# =============================================================================
wgs = []

# -----------------------------------------------------------------------------
# Straight waveguide (reference)
# -----------------------------------------------------------------------------
wg = Waveguide(**PARAM_WG)
wg.start([-2, 4.5, 0.050])
wg.linear([27, 4.5, 0.050], mode='ABS')
wg.end()
wgs.append(wg)

# -----------------------------------------------------------------------------
# MZI array (6 interferometers)
# -----------------------------------------------------------------------------
for i in range(6):
    wg = Waveguide(**PARAM_WG)
    wg.start([-2, 5 + i * 0.080, 0.500])
    wg.linear([10, 0, 0], mode='INC')                    # Input straight
    wg.mzi(dy=(-1) ** i * 0.037, dz=0, fx=sin)          # MZI
    wg.linear([27, 5 + i * 0.080, 0.500], mode='ABS')   # Output straight
    wg.end()
    wgs.append(wg)


# =============================================================================
# CIRCUIT (Device)
# =============================================================================
circuit = Device(**PARAM_GC)

# Add waveguides to circuit (automatically creates 'base' cell)
circuit.add(wgs)

# Plot the circuit
circuit.plot2d(show=False)
# circuit.plot3d()  # Uncomment for 3D plot


# =============================================================================
# G-CODE EXPORT
# =============================================================================
# Method 1: Using Device's built-in pgm() method
# circuit.pgm()

# Method 2: Using PGMCompiler directly (more control)
with PGMCompiler(**PARAM_GC) as G:
    G.tic()  # Print start time
    with G.repeat(6):  # Multiscan: repeat 6 times
        for i, wg in enumerate(wgs):
            G.comment(f' +--- Mode: {i + 1} ---+')
            G.write(wg.points)
    G.toc()  # Print end time
    G.go_origin()  # Return to origin

print("Done! G-Code saved to MZIs_basic.pgm")
