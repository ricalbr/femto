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
* **Cells**: Containers for organizing components (like layers in a layout)
* **Device**: Top-level object that holds cells and generates G-Code
* **PGMCompiler**: Low-level G-Code generation for laser fabrication

Step 1: Import Required Modules
-------------------------------

.. code-block:: python

   from femto.curves import sin
   from femto.device import Device
   from femto.pgmcompiler import PGMCompiler
   from femto.waveguide import Waveguide

Step 2: Define Waveguide Parameters
-----------------------------------

.. code-block:: python

   PARAM_WG = dict(
       scan=4,
       speed=7.5,
       depth=0.050,
       radius=25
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

Step 4: Define Fabrication Parameters
-------------------------------------

.. code-block:: python

   PARAM_GC = dict(
       filename='MZIs.pgm',
       laser='PHAROS',
       samplesize=(25, 10),
       rotation_angle=0.0
   )

Step 5: Create Device and Add Waveguides
----------------------------------------

.. code-block:: python

   # Create circuit device
   circuit = Device(**PARAM_GC)

   # Add waveguides to circuit
   for wg in wgs:
       circuit.add(wg)

   # Plot the circuit
   circuit.plot2d()

Step 6: Generate G-Code
-----------------------

.. code-block:: python

   # Export G-Code file
   with PGMCompiler(**PARAM_GC) as G:
       G.tic()
       with G.repeat(6):
           for i, wg in enumerate(wgs):
               G.comment(f' +--- Mode: {i + 1} ---+')
               G.write(wg.points)
       G.toc()
       G.go_origin()

Step 7: Advanced Usage
----------------------

Using Cells for Organization:

.. code-block:: python

   from femto.device import Cell
   from femto.trench import TrenchColumn
   from femto.marker import Marker

   circuit = Device(**PARAM_GC)

   # Create cells for different layers
   waveguides_cell = Cell(name='waveguides')
   trenches_cell = Cell(name='trenches')
   markers_cell = Cell(name='markers')

   # Add waveguides to cell
   for wg in wgs:
       waveguides_cell.add(wg)

   # Add trenches
   tcol = TrenchColumn(x_center=10, n_pillars=3, **PARAM_TC)
   tcol.dig_from_waveguide(wgs)
   trenches_cell.add(tcol)

   # Add markers
   mk = Marker(**PARAM_WG)
   mk.text('MZI_01', origin=[0.5, 0.5], height=0.25)
   markers_cell.add(mk)

   # Add cells to device
   circuit.add(waveguides_cell)
   circuit.add(trenches_cell)
   circuit.add(markers_cell)

   # Generate all G-Code
   circuit.pgm()

Next Steps
----------

* Explore the :doc:`api/femto` reference for detailed API documentation
* Check the examples directory in the repository for more complex circuits
* Read about specific components: :ref:`Waveguides <waveguide>`, :ref:`Trenches <trench>`, :ref:`Markers <marker>`
