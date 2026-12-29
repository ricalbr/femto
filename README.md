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
[![Codecov](https://codecov.io/gh/ricalbr/femto/branch/main/graph/badge.svg?token=1E69VOP4ED)](https://codecov.io/gh/ricalbr/femto)
[![Tests](https://github.com/ricalbr/femto/actions/workflows/tests.yml/badge.svg)](https://github.com/ricalbr/femto/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/femto/badge/?version=latest)](https://femto.readthedocs.io/en/latest/?badge=latest)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/ricalbr/femto/main.svg)](https://results.pre-commit.ci/latest/github/ricalbr/femto/main)

</div>

`femto` is an open-source package for the design of integrated optical circuits fabricated with femtosecond laser writing. The library consists of a growing list of parts and modules, which can be composed to construct complex optical components and large circuits. The optical components can be plotted and exported to a `.pgm` file for the fabrication of the circuit on Aerotech A3200 stages.

## Table of Contents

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

#### Import Required Modules

```python
from femto.curves import sin
from femto.device import Device
from femto.marker import Marker
from femto.pgmcompiler import PGMCompiler
from femto.waveguide import Waveguide
```

#### Define Waveguide Parameters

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

#### Create Waveguides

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

#### Define Fabrication Parameters

```python
PARAM_GC = dict(
    filename='MZIs.pgm',
    laser='PHAROS',
    samplesize=(25, 10),
    rotation_angle=0.0,
)
```

#### Create Device and Add Waveguides

```python
# Create circuit device
circuit = Device(**PARAM_GC)

# Add waveguides to circuit
circuit.add(wgs)

# Plot the circuit
circuit.plot2d()
```

#### Organize the Chip in Layers

```python
mk = Marker()
mk.cross([1, 1])

circuit = Device(**PARAM_GC)
circuit.add(wgs, layer='waveguides')
circuit.add(mk, layer='markers')

circuit.off('markers')          # hide a layer, it is also skipped in the fabrication files
circuit.plot2d(view='bottom')   # look at the chip from the bottom
circuit.pgm()                   # G-Code files of the active layers
circuit.gds()                   # GDS file of the active layers
circuit.export()                # save the objects of all the layers...

new_circuit = Device(**PARAM_GC)
new_circuit.load('EXPORT')      # ...and load them back
```

#### Generate G-Code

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

## Examples

The `examples/` directory contains complete working examples:

| Example | Description |
|---------|-------------|
| `base_example.py` | Basic MZI array with straight waveguides |
| `mzi_plain.py` | MZI interferometers with multiscan waveguides |
| `mzi_trench.py` | Complete circuit with waveguides, markers, and isolation trenches |
| `heaters.py` | Photolithography masks (GDS) for heaters, contacts and pads of 8- and 20-mode processors |
| `advanced_example.py` | Nasu waveguides, custom splines, 3D bridges, markers |

Run an example:
```bash
python examples/base_example.py
```

## Documentation

The complete documentation is available at [femto.readthedocs.io](https://femto.readthedocs.io/en/latest/).

## Issues

To request features or report bugs, open an issue [here](https://github.com/ricalbr/femto/issues).

<p align="right">(<a href="#top">back to top</a>)</p>

---

![image](https://github.com/user-attachments/assets/8f952e70-cde9-41cd-81f8-58a0ab947620)

You can finally rest, femto-writer...
