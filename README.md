<div id="top"></div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://user-images.githubusercontent.com/45992199/205449385-341529d6-0575-430c-a0b4-62f50579db19.svg" width="480">
    <img alt="Logo" src="https://user-images.githubusercontent.com/45992199/205449527-d349ee82-39fb-4e1f-b25b-dbd2260ad9a4.svg" width="480">
  </picture>
</div>

<p align="center">
  <br>
  <br>
  Python library for the design of femtosecond laser-written integrated photonic circuits.
</p>

<div align="center">

[![Latest version](https://img.shields.io/static/v1?label=version&message=2.0.0&color=yellowgreen)](https://github.com/ricalbr/femto/releases/latest)
[![Python 3.11 +](https://img.shields.io/static/v1?label=python&message=3.11%20%2B&color=blueviolet)](https://www.python.org)
[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

[![Codecov](https://codecov.io/gh/ricalbr/femto2/branch/main/graph/badge.svg?token=1E69VOP4ED)](https://codecov.io/gh/ricalbr/femto2)
[![Tests](https://github.com/ricalbr/femto/actions/workflows/tests.yml/badge.svg)](https://github.com/ricalbr/femto/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/femto2/badge/?version=latest)](https://femto2.readthedocs.io/en/latest/?badge=latest)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/ricalbr/femto2/main.svg)](https://results.pre-commit.ci/latest/github/ricalbr/femto2/main)

</div>

`femto` is an open-source package for the design of integrated optical circuits written with femtosecond laser.
The library consists of a growing list of parts and modules, which can be composed to construct complex optical components and large circuits.
The optical components can be plotted and exported to a `.pgm` file for the fabrication of the circuit on Aerotech A3200 stages.

## <img src="https://mir-s3-cdn-cf.behance.net/project_modules/disp/511fdf30195555.560572b7c51e9.gif" alt="femto logo" width="32"> Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Key Features](#key-features)
- [Examples](#examples)
- [Documentation](#documentation)
- [Issues](#issues)

## Installation

The package can be installed using `pip` (Python 3.11+)

```bash
python3 -m venv .venvs/femto
source .venvs/femto/bin/activate
pip install git+https://github.com/ricalbr/femto.git
```

<p align="right">(<a href="#top">back to top</a>)</p>

## Quick Start

Here is a brief example on how to use the library.

### 1. Import Required Modules

```python
from femto.curves import sin
from femto.device import Device, Cell
from femto.pgmcompiler import PGMCompiler
from femto.waveguide import Waveguide
```

### 2. Define Waveguide Parameters

```python
PARAM_WG = dict(
    scan=4,
    speed=7.5,
    depth=0.050,
    radius=25,
    pitch=0.080,
    int_dist=0.007,
    int_length=0.0,
    arm_length=1.5,
)
```

### 3. Create Waveguides

```python
wgs = []

# Straight waveguide
wg = Waveguide(**PARAM_WG)
wg.start([-2, 4.5, 0.050])
wg.linear([27, 4.5, 0.050], mode='ABS')
wg.end()
wgs.append(wg)

# MZI array
for i in range(6):
    wg = Waveguide(**PARAM_WG)
    wg.start([-2, 5 + i * 0.080, 0.500])
    wg.linear([10, 0, 0], mode='INC')
    wg.mzi(dy=(-1) ** i * 0.037, dz=0, fx=sin)
    wg.linear([27, 5 + i * 0.080, 0.500], mode='ABS')
    wg.end()
    wgs.append(wg)
```

### 4. Define Fabrication Parameters

```python
PARAM_GC = dict(
    filename='MZIs.pgm',
    laser='PHAROS',
    samplesize=(25, 10),
    rotation_angle=0.0,
)
```

### 5. Create Device and Add Waveguides

```python
# Create circuit device
circuit = Device(**PARAM_GC)

# Add waveguides to circuit
circuit.add(wgs)

# Plot the circuit
circuit.plot2d()
```

### 6. Generate G-Code

```python
# Export G-Code file
with PGMCompiler(**PARAM_GC) as G:
    G.tic()
    with G.repeat(6):
        for i, wg in enumerate(wgs):
            G.comment(f' +--- Mode: {i + 1} ---+')
            G.write(wg.points)
    G.toc()
    G.go_origin()
```

## Key Features

### Waveguides
- **Multi-scan Waveguides**: Standard waveguides with multiple scans for increased cross-section
- **Nasu Waveguides**: Special waveguides with adjacent scans for mode-size conversion
- **Bend profiles**: Sinusoidal, circular, Euler, spline, tanh, erf, arctan, and custom curves
- **Components**: Directional couplers, Mach-Zehnder interferometers, S-bends, double bends, 3D bridges

### Trenches
- **Isolation trenches**: Automatic generation from waveguide layouts
- **Trench columns**: Arrays of trenches with configurable pillars and bridge structures
- **Toolpath generation**: Spiral + zig-zag filling patterns for efficient fabrication

### Markers
- **Alignment markers**: Crosses, rulers, meanders, boxes
- **Text ablation**: Stencil font text for sample identification
- **Custom ablation**: Arbitrary polygonal chains

### G-Code Generation
- **PGMCompiler**: Low-level G-Code generation for Aerotech A3200
- **Transformations**: Rotation, translation, flip, homothety (refractive index compensation)
- **Warp compensation**: Surface mapping correction using RBF interpolation
- **Context managers**: `repeat()`, `for_loop()`, `axis_rotation()` for structured G-Code

### Organization
- **Cell**: Container for grouping components (waveguides, markers, trenches)
- **Device**: Top-level object managing cells, plotting, and G-Code export
- **Spreadsheet**: Automated Excel report generation with fabrication parameters

## Examples

The `examples/` directory contains complete working examples:

| Example | Description |
|---------|-------------|
| `base_example.py` | Basic MZI array with straight waveguides |
| `mzi_plain.py` | MZI interferometers with multiscan waveguides |
| `mzi_trench.py` | Complete circuit with waveguides, markers, and isolation trenches |

Run an example:
```bash
python examples/base_example.py
```

## Documentation

The complete documentation is available at [femto2.readthedocs.io](https://femto2.readthedocs.io/en/latest/).

### User Guide
- [About](https://femto2.readthedocs.io/en/latest/guide/about.html) - Overview of the library
- [Installation](https://femto2.readthedocs.io/en/latest/guide/install.html) - Detailed installation instructions
- [Tutorial](https://femto2.readthedocs.io/en/latest/guide/tutorial.html) - Step-by-step guide

### API Reference
- [femto](https://femto2.readthedocs.io/en/latest/api/femto.html) - Main package
- [femto.circuits](https://femto2.readthedocs.io/en/latest/api/femto.circuits.html) - Circuit components
- [femto.curves](https://femto2.readthedocs.io/en/latest/api/femto.curves.html) - Bend profile functions
- [femto.device](https://femto2.readthedocs.io/en/latest/api/femto.device.html) - Device and Cell classes
- [femto.helpers](https://femto2.readthedocs.io/en/latest/api/femto.helpers.html) - Helper functions
- [femto.laserpath](https://femto2.readthedocs.io/en/latest/api/femto.laserpath.html) - Base LaserPath class
- [femto.logger](https://femto2.readthedocs.io/en/latest/api/femto.logger.html) - Logging utilities
- [femto.marker](https://femto2.readthedocs.io/en/latest/api/femto.marker.html) - Marker class
- [femto.pgmcompiler](https://femto2.readthedocs.io/en/latest/api/femto.pgmcompiler.html) - PGMCompiler class
- [femto.rasterimage](https://femto2.readthedocs.io/en/latest/api/femto.rasterimage.html) - Bitmap image support
- [femto.spreadsheet](https://femto2.readthedocs.io/en/latest/api/femto.spreadsheet.html) - Spreadsheet generation
- [femto.text](https://femto2.readthedocs.io/en/latest/api/femto.text.html) - Text rendering
- [femto.trench](https://femto2.readthedocs.io/en/latest/api/femto.trench.html) - Trench and TrenchColumn classes
- [femto.waveguide](https://femto2.readthedocs.io/en/latest/api/femto.waveguide.html) - Waveguide and NasuWaveguide classes
- [femto.writer](https://femto2.readthedocs.io/en/latest/api/femto.writer.html) - Writer classes for plotting/G-Code

## Issues

To request features or report bugs, open an issue [here](https://github.com/ricalbr/femto/issues).

<p align="right">(<a href="#top">back to top</a>)</p>

---

![image](https://github.com/user-attachments/assets/8f952e70-cde9-41cd-81f8-58a0ab947620)

You can finally rest, femto-writer...