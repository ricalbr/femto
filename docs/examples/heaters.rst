Heaters Example
===============

.. literalinclude:: ../../examples/heaters.py
   :language: python
   :linenos:

This example demonstrates:

* Defining heaters, contacts and pads from the isolation trenches with ``PatchLayer``
* Using an independent ground for each trench column
* Designing custom pads
* Adding ``Marker`` objects for the alignment of the masks
* Exporting a GDS file using ``Device.gds()``

How it works
------------

Each bridge of glass between two trenches hosts a resistor. The heater film covers the whole column, and the trenches
divide it into resistors. Each resistor has a signal port on one side of the column and a ground port on the other side.
Half of the signal ports are connected to the pads on the top edge of the sample, the other half to the ones on the
bottom edge. All the ground ports of a column are connected to a ground that is not shared with the other columns.

All the dimensions can be changed, for example:

.. code-block:: python

   pl = PatchLayer(
       samplesize=(40, 15),
       pad_pitch=0.500,
       pad_size=(0.350, 2.0),
       ground_width=0.400,
       lead_width=0.040,
   )
   pl.heat_from_trenches(columns, remove=[0])

Contacts are drawn as a regular fan-out. If it does not fit, or if there is an obstacle, the contacts are routed along
the shortest path that avoids trenches, obstacles and other contacts. The position of the pads can also be chosen by
hand, and two points can be connected with the same algorithm:

.. code-block:: python

   # Pads in custom positions
   pl.heat_from_trenches(column, pads=[(3.0, 1.5), (4.2, 1.5), (3.0, 13.5), (4.2, 13.5)])

   # Manual connections
   pl.heat_from_trenches(column, wire=False)
   pl.add_pad((8.0, 2.0))
   pl.connect(pl.ports[0], (8.0, 2.0), start_dir='W')

Layers
------

* ``1/0``: heaters
* ``2/0``: contacts, grounds and pads
* ``10/0``: trenches, for reference
* ``11/0``: waveguides, for reference
* ``12/0``: markers written by the laser, for reference
* ``99/0``: border of the sample, for reference

Each layer of the device is a cell of the file, and layers that are off are not exported. Use ``gds(view='bottom')`` to
mirror the design. The numbers of the reference layers can be changed with ``GDSWriter(param, layers={'trench': (20, 0)})``.

Alignment shapes are added to both the heaters and the contacts layers. The origin of the file is the lower-left corner
of the sample.

**Run it:**

.. code-block:: bash

   python examples/heaters.py

**Output:**

* ``UPP_8.gds`` - Masks of the 8-mode processor
* ``UPP_20.gds`` - Masks of the 20-mode processor
