Tutorial
========

This tutorial provides a step-by-step guide to creating your first integrated photonic circuit using ``femto``.

Prerequisites
-------------

Make sure you have ``femto`` installed following the :doc:`install` guide.

Basic Concepts
--------------

``femto`` organizes optical circuits using:

* **Waveguides**: Multi-scan or Nasu waveguides with bends, couplers, and interferometers
* **Layers**: Containers for organizing components, they can be turned on and off
* **Device**: Top-level object that holds the layers and generates G-Code and GDS files
* **PGMCompiler**: Low-level G-Code generation for laser fabrication

Step 1: Import Required Modules
-------------------------------

.. code-block:: python

   from femto.curves import sin, circ, spline
   from femto.device import Device
   from femto.pgmcompiler import PGMCompiler
   from femto.waveguide import Waveguide, NasuWaveguide
   from femto.marker import Marker
   from femto.trench import TrenchColumn

Step 2: Define Waveguide Parameters
-----------------------------------

.. code-block:: python

   PARAM_WG = dict(
       scan=4,              # Number of scans (passes)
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
       samplesize=(25, 10), # Sample size (x, y) [mm]
   )

Step 3: Create Waveguides
-------------------------

Create a simple straight waveguide:

.. code-block:: python

   wgs = []

   # Single waveguide
   wg = Waveguide(**PARAM_WG)
   wg.start([-2, 4.5, 0.050])
   wg.linear([27, 4.5, 0.050], mode='ABS')
   wg.end()
   wgs.append(wg)

Create Mach-Zehnder interferometers:

.. code-block:: python

   # MZI array
   for i in range(6):
       wg = Waveguide(**PARAM_WG)
       wg.start([-2, 5 + i * 0.080, 0.500])
       wg.linear([10, 0, 0], mode='INC')
       wg.mzi(dy=(-1)**i * 0.037, dz=0, fx=sin)
       wg.linear([27, 5 + i * 0.080, 0.500], mode='ABS')
       wg.end()
       wgs.append(wg)

**Waveguide Methods:**

- ``start(pos)`` - Initialize waveguide at position ``[x, y, z]``
- ``linear(vec, mode)`` - Add straight segment (ABS/INC)
- ``bend(dy, dz, fx, ...)`` - Add single S-bend with profile ``fx``
- ``double_bend(dy1, dz1, dy2, dz2, fx, ...)`` - Two consecutive bends
- ``coupler(dy, dz, fx, ...)`` - Directional coupler (two bends + straight)
- ``mzi(dy, dz, fx, ...)`` - Mach-Zehnder interferometer (two couplers + arm)
- ``add_curve_points(points, ...)`` - Add arbitrary curve points
- ``end()`` - Finalize waveguide

**Available Profile Functions** (from ``femto.curves``):
- ``sin`` - Sinusoidal (default, smooth)
- ``circ`` - Circular arcs
- ``spline`` - Cubic spline with customizable derivatives
- ``spline_bridge`` - Symmetric 3D bridge
- ``tanh``, ``erf``, ``arctan``, ``rad``, ``abv`` - Sigmoidal profiles
- ``euler``, ``euler_S2``, ``euler_S4`` - Euler bends
- ``sine_curvature``, ``flat_sine``, ``septic``, ``tapered_arc`` - S-bends with zero curvature at both ends
- ``joined_arc`` - S-bend to be joined to other bends without curvature jumps
- ``arc`` - Single circular arc
- ``double_sin`` - Double sinusoidal with matched curvature
- ``jack_curve`` - Custom polynomial profile

By default the length of a bend is that of a circular S-bend, so the other profiles are tighter than ``radius``. Use
``sbend_dx`` to compute the length for which ``radius`` is the actual minimum curvature radius:

.. code-block:: python

   dx = sbend_dx(sine_curvature, dy=wg.dy_bend, radius=wg.radius)
   wg.bend(dy=wg.dy_bend, dz=0, fx=sine_curvature, disp_x=dx)

With ``joined_arc`` the curvature is ramped only where the bend meets a straight segment. For example, a coupler without
a straight interaction region is:

.. code-block:: python

   dx = sbend_dx(joined_arc, dy=wg.dy_bend, radius=wg.radius)
   wg.bend(dy=wg.dy_bend, dz=0, fx=joined_arc, disp_x=dx, ramp_start=True, ramp_end=False)
   wg.bend(dy=-wg.dy_bend, dz=0, fx=joined_arc, disp_x=dx, ramp_start=False, ramp_end=True)

Step 4: Define Fabrication Parameters
-------------------------------------

.. code-block:: python

   PARAM_GC = dict(
       filename='MZIs.pgm',       # Output G-Code filename
       laser='PHAROS',            # Laser type: PHAROS, CARBIDE, ANT, UWE
       samplesize=(25, 10),       # Sample dimensions (x, y) [mm]
       rotation_angle=0.0,        # Rotation [deg]
       aerotech_angle=0.0,        # Part rotation (G84) [deg]
       shift_origin=(0.0, 0.0),   # Origin shift (x, y) [mm]
       flip_x=False,              # Flip x coordinates
       flip_y=False,              # Flip y coordinates
       warp_flag=False,           # Enable warp compensation
       minimal_gcode=True,        # Optimize G-Code output
       speed_pos=5.0,             # Positioning speed [mm/s]
       long_pause=0.5,            # Long pause [s]
       short_pause=0.05,          # Short pause [s]
   )

Step 5: Create Device and Add Waveguides
----------------------------------------

.. code-block:: python

   # Create circuit device
   circuit = Device(**PARAM_GC)

   # Add waveguides to circuit (automatically creates 'base' layer)
   circuit.add(wgs)

   # Plot the circuit
   circuit.plot2d()    # 2D plot
   circuit.plot3d()    # 3D plot

Step 6: Generate G-Code with PGMCompiler
----------------------------------------

.. code-block:: python

   # Export G-Code file using context manager
   with PGMCompiler(**PARAM_GC) as G:
       G.tic()                              # Print start time
       with G.repeat(6):                    # Repeat 6 times (multiscan)
           for i, wg in enumerate(wgs):
               G.comment(f' +--- Mode: {i + 1} ---+')
               G.write(wg.points)           # Write waveguide points
       G.toc()                              # Print end time
       G.go_origin()                        # Return to origin

**PGMCompiler Key Methods:**

- ``write(points)`` - Convert (x,y,z,f,s) array to G-Code
- ``repeat(n)`` - Context manager for REPEAT loop
- ``for_loop(var, n)`` - Context manager for FOR loop with variable
- ``axis_rotation(angle)`` - Context manager for G84 rotation
- ``mode('ABS'/'INC')`` - Set absolute/incremental mode
- ``move_to(pos)`` - Move with shutter OFF
- ``shutter('ON'/'OFF')`` - Control laser shutter
- ``dwell(time)`` - Add pause (G4)
- ``comment(text)`` - Add comment
- ``tic()``/``toc()`` - Time markers
- ``close()`` - Write .pgm file

Step 7: Advanced Usage - Layers for Organization
------------------------------------------------

Organize components into logical layers:

.. code-block:: python

   circuit = Device(**PARAM_GC)

   # Add waveguides to a layer, it is created automatically
   circuit.add(wgs, layer='waveguides')

   # Add trenches (isolation trenches around waveguides)
   from femto.trench import TrenchColumn
   PARAM_TC = dict(
       n_pillars=3,
       length=1.0,
       nboxz=4,
       deltaz=0.0015,
       h_box=0.075,
       base_folder='',
   )
   xc = PARAM_GC['samplesize'][0] / 2
   ymin = min(wg.y_init for wg in wgs)
   ymax = max(wg.y_init for wg in wgs)
   col = TrenchColumn(x_center=xc, y_min=ymin, y_max=ymax, **PARAM_TC)
   col.dig_from_waveguide(wgs)
   circuit.add(col, layer='trenches')

   # Add markers
   mk = Marker(**PARAM_WG)
   mk.cross([PARAM_GC['samplesize'][0] / 2, 4.0])
   circuit.add(mk, layer='markers')

   # Generate all G-Code (creates separate .pgm files per layer)
   circuit.pgm()

   # Generate fabrication spreadsheet
   circuit.xlsx(metadata={'laboratory': 'CAPABLE', 'material': 'Eagle-XG'})

**Turn layers on and off.** Layers that are off are hidden in the plots and they are skipped by ``pgm()``, ``gds()``
and ``xlsx()``. In the plot, click on the legend to show or hide a layer, and on
the ``Close Shutter`` button to show or hide the path written with the shutter closed.

The buttons of the 2D plot flip the axes and set an equal aspect ratio. In the 3D plot, drag to rotate the chip, scroll to
zoom, and use the buttons to move to the top, bottom or side view. ``Zoom To Circuit`` shows only the region with
waveguides and trenches.

.. code-block:: python

   circuit.off('markers')               # turn off one or more layers
   circuit.on('markers')                # turn on one or more layers, on() for all of them
   circuit.toggle('markers')            # change the state of a layer
   circuit.only('trenches')             # turn off all the other layers
   print(circuit)                       # list the layers with their content
   circuit['waveguides'].objects        # objects of a layer, by type

**Look at the top or at the bottom of the chip.** The view does not change the coordinates of the objects. The bottom
view is the one obtained by turning the chip over around the `x` axis. The bottom facet is at ``z=0``.

.. code-block:: python

   circuit.plot2d(view='bottom')
   circuit.plot3d(view='bottom', angle=180)

**Save and load.** Each layer is saved in a different folder, also the ones that are off.

.. code-block:: python

   circuit.export()                     # EXPORT/WAVEGUIDES, EXPORT/TRENCHES, ...

   new_circuit = Device(**PARAM_GC)
   new_circuit.load('EXPORT')                                      # all the layers
   new_circuit.load('EXPORT/WAVEGUIDES', layer='old-waveguides')   # a single layer, with a new name

**Export a GDS file.** ``Device.gds()`` exports the active layers with ``GDSWriter``, that can also be used alone:

.. code-block:: python

   from femto.writer import GDSWriter

   circuit.gds()

   wr = GDSWriter(PARAM_GC, objects=wgs, layers={'waveguide': (5, 0)})
   wr.gds('waveguides')

Step 8: Using Nasu Waveguides
-----------------------------

For mode-size converters (fan-in/fan-out):

.. code-block:: python

   from femto.waveguide import NasuWaveguide, coupler

   # Nasu waveguide parameters
   PARAM_NWG = {**PARAM_WG, 'adj_scan': 5, 'adj_scan_shift': (0, 0.0004, 0)}

   # Create directional coupler with Nasu waveguides
   mode1, mode2 = coupler(PARAM_NWG, fx=sin, nasu=True)

   # Or create manually
   nwg = NasuWaveguide(**PARAM_NWG)
   nwg.start([-2, 0, 0.035])
   nwg.linear([10, 0, 0], mode='INC')
   # ... add bends, couplers, etc.
   nwg.end()

Step 9: Custom Curves and 3D Bridges
------------------------------------

Create custom spline curves with specific derivatives:

.. code-block:: python

   # Custom spline with zero derivatives at endpoints
   wg.bend(
       disp_x=5.0,
       dy=0.08,
       dz=0.01,
       fx=spline,
       y_derivatives=((0.0, 0.0), (0.0, 0.0)),
       z_derivatives=((0.0, 0.0), (0.0, 0.0)),
   )

Create 3D bridges (waveguide crossings):

.. code-block:: python

   # Symmetric bridge: goes up and down
   wg.bend(disp_x=10.0, dy=0.06, dz=0.03, fx=spline_bridge)

Step 10: Markers and Text
-------------------------

Add alignment markers and sample identification:

.. code-block:: python

   mk = Marker(scan=1, speed=4, depth=0.001, speed_pos=5, lx=1, ly=0.05)

   # Cross marker
   mk.cross([12.5, 5.0], lx=1.0, ly=0.05)

   # Ruler with ticks
   mk.ruler(y_ticks=np.linspace(0, 10, 21), lx=0.5, lx2=0.3)

   # Meander pattern
   mk.meander([0, 0], [10, 5], width=1, delta=0.01, orientation='x')

   # Text label
   mk.text('MZI_01', origin=[0.5, 0.5], height=0.25, font='stencil')

   # Custom ablation
   mk.ablation([[0, 0], [5, 0], [5, 1], [0, 1]], shift=0.001)

Step 11: Warp Compensation
--------------------------

Compensate for sample surface warp:

.. code-block:: python

   # 1. Generate sampling script
   from femto.pgmcompiler import sample_warp
   sample_warp(pts_x=9, pts_y=9, margin=2, parameters=PARAM_GC)
   # Run SAMPLE_WARP.pgm on machine, measure Z at each point
   # Creates POS.txt with (x, y, z) coordinates

   # 2. Enable warp compensation in PARAM_GC
   PARAM_GC['warp_flag'] = True

   # 3. Recompile - points will be Z-compensated automatically

Complete Example
----------------

See ``examples/base_example.py``, ``examples/mzi_plain.py``, and ``examples/mzi_trench.py`` for complete working examples.

Next Steps
----------

* Explore the :doc:`../api/femto` reference for detailed API documentation
* Check the examples directory in the repository for more complex circuits
* Read about specific components:
  - :doc:`Waveguides <../api/femto.waveguide>`
  - :doc:`Trenches <../api/femto.trench>`
  - :doc:`Markers <../api/femto.marker>`
  - :doc:`PGMCompiler <../api/femto.pgmcompiler>`
