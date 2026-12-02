#!/usr/bin/env python3
"""
MZI Plain Example: Mach-Zehnder interferometers with multiscan waveguides.

This example demonstrates:
- Multiscan waveguide parameters
- MZI creation with sinusoidal bends
- Using Device.pgm() for automatic G-Code generation
- Using PGMCompiler for custom G-Code export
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
SAMPLE_Y: float = 2.0

# =============================================================================
# WAVEGUIDE PARAMETERS
# =============================================================================
PARAM_WG = dict(
    scan=6,              # Number of scans
    speed=20,            # Writing speed [mm/s]
    radius=15,           # Bend radius [mm]
    depth=0.035,         # Focal depth [mm]
    pitch=0.080,         # Waveguide pitch [mm]
    pitch_fa=0.127,      # Fan-in/fan-out pitch [mm]
    int_dist=0.007,      # Coupler interaction distance [mm]
    int_length=0.0,      # Coupler interaction length [mm]
    arm_length=1.5,      # MZI arm length [mm]
    lsafe=2,             # Safe distance from facet [mm]
    x_init=-2.0,         # Initial x position [mm]
    y_init=1,            # Initial y position [mm]
    samplesize=(SAMPLE_X, SAMPLE_Y),
)

# =============================================================================
# G-CODE PARAMETERS
# =============================================================================
PARAM_GC = dict(
    filename='MZI_multiscan.pgm',
    laser='pharos',
    samplesize=(SAMPLE_X, SAMPLE_Y),
    rotation_angle=0.0,
    minimal_gcode=True,
)


# =============================================================================
# MZI ARRAY
# =============================================================================
mzi = []
for i in range(2):
    wg = Waveguide(**PARAM_WG)
    wg.start([wg.x_init, wg.y_init - (0.5 - i) * PARAM_WG['pitch'], wg.depth])
    wg.linear([5, 0, 0])  # Input straight (INC mode by default)
    wg.mzi(dy=(-1) ** i * wg.dy_bend, dz=0, arm_length=wg.arm_length, fx=sin)
    x_end = wg.x_end if wg.x_end is not None else SAMPLE_X + wg.lsafe
    wg.linear([x_end, None, None], mode='ABS')  # Output straight to facet
    wg.end()
    mzi.append(wg)


# =============================================================================
# DEVICE & PLOTTING
# =============================================================================
dev = Device(**PARAM_GC)
dev.add(mzi)

# Plot
dev.plot3d()


# =============================================================================
# G-CODE GENERATION
# =============================================================================

# -----------------------------------------------------------------------------
# Method 1: Device's built-in pgm() method (simple)
# -----------------------------------------------------------------------------
# dev.pgm()  # Creates BASE_WG.pgm

# -----------------------------------------------------------------------------
# Method 2: PGMCompiler for custom control
# -----------------------------------------------------------------------------
with PGMCompiler(**PARAM_GC) as G:
    G.tic()  # Print start time
    with G.repeat(PARAM_WG['scan']):
        for i, wg in enumerate(mzi):
            G.comment(f'Mode: {i + 1}')
            G.write(wg.points)
    G.toc()  # Print end time

print("Done! G-Code saved to MZI_multiscan.pgm")