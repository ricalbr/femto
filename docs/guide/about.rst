About
=====

``femto`` is an open-source Python package for the design of integrated optical circuits
written with femtosecond laser direct writing. The library consists of a growing list of
parts and modules, which can be composed to construct complex optical components and large
photonic circuits. The optical components can be plotted and exported to G-Code (``.pgm``)
files for fabrication on Aerotech A3200 motion controllers.

Key Features
------------

Waveguides
~~~~~~~~~~

* **Multi-scan Waveguides** (``Waveguide``): Standard waveguides written with multiple
  overlapping scans to achieve larger cross-sections and lower loss.
* **Nasu Waveguides** (``NasuWaveguide``): Waveguides with adjacent parallel scans
  for adiabatic mode-size conversion (fan-in/fan-out to fiber arrays).
* **Bend Profiles**: Extensive library of parametric curve functions:
  - Sinusoidal (``sin``) - Smooth, low-loss bends
  - Circular (``circ``) - Constant curvature
  - Euler (``euler``, ``euler_S2``, ``euler_S4``) - Clothoid transitions
  - Smooth (``sine_curvature``, ``flat_sine``, ``septic``, ``tapered_arc``) - Zero curvature at both ends
  - Joined (``joined_arc``) - Consecutive bends without curvature jumps
  - Spline (``spline``, ``spline_bridge``) - Customizable with endpoint derivatives
  - Sigmoidal (``tanh``, ``erf``, ``arctan``, ``rad``, ``abv``)
  - Double sinusoidal (``double_sin``) - Matched curvature junctions
* **Components**:
  - Single S-bends (``bend``)
  - Double bends (``double_bend``)
  - Directional couplers (``coupler``)
  - Mach-Zehnder interferometers (``mzi``)
  - 3D bridges/crossings (``spline_bridge``)
  - Arbitrary curve points (``add_curve_points``)

Trenches
~~~~~~~~

* **Trench** (``Trench``): Single isolation trench block with spiral + zig-zag
  toolpath generation for efficient material removal.
* **TrenchColumn** (``TrenchColumn``): Column of isolation trenches automatically
  generated from waveguide layouts. Features:
  - Automatic trench generation from waveguide paths (``dig_from_waveguide``)
  - Configurable support pillars
  - Trench bed generation beneath waveguide layer
  - Multi-layer (z-stack) writing with adjustable step size

Markers
~~~~~~~

* **Alignment Markers**: Crosses (``cross``), rulers (``ruler``), meanders (``meander``)
* **Text Ablation**: Stencil font text for sample identification (``text``)
* **Custom Ablation**: Arbitrary polygonal chains (``ablation``, ``box``)

G-Code Generation
~~~~~~~~~~~~~~~~~

* **PGMCompiler** (``PGMCompiler``): Low-level G-Code compiler for Aerotech A3200:
  - Context managers for structured code: ``repeat()``, ``for_loop()``, ``axis_rotation()``
  - Geometric transformations: rotation, translation, flip, homothety (refractive index)
  - Warp compensation via RBF interpolation of surface mapping data
  - Shutter control with automatic dwell timing
  - Minimal G-Code optimization mode
* **Device.pgm()**: High-level automatic G-Code generation per layer

Organization
~~~~~~~~~~~~

* **Layer** (``Layer``): Container for grouping components (waveguides, markers, trenches, patches).
  Layers can be turned on and off, each layer generates separate G-Code files.
* **Device** (``Device``): Top-level circuit container managing layers, plotting,
  G-Code export, and spreadsheet generation.

Visualization
~~~~~~~~~~~~~

* **2D/3D Plotting**: Interactive Plotly-based visualization (``plot2d``, ``plot3d``)
* **Export**: Save plots as HTML, PNG, SVG, PDF
* **Shutter State Visualization**: Distinguish writing (shutter ON) vs. movement (OFF)

Fabrication Support
~~~~~~~~~~~~~~~~~~~

* **Spreadsheet Export** (``Spreadsheet``): Automated Excel reports with:
  - Waveguide parameters (power, speed, scan count, etc.)
  - Coupler/MZI specifications
  - Fabrication time estimates
  - Laser and sample metadata
* **Warp Compensation**: Sample surface mapping via ``sample_warp`` utility
* **Pickle Export/Import**: Serialize/deserialize circuit objects for reuse

Supported Lasers
~~~~~~~~~~~~~~~~

* **PHAROS** (Light Conversion) - Pockels cell shutter
* **CARBIDE** (Light Conversion) - Pockels cell shutter
* **ANT** - Specialized configuration
* **UWE** - Mechanical shutter

Applications
~~~~~~~~~~~~

* Photonic integrated circuits (PICs)
* Quantum photonic circuits
* Mode converters and spot-size converters
* Interferometric sensors
* Waveguide lasers and amplifiers
* 3D waveguide crossings and bridges
