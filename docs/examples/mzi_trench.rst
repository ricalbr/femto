MZI with Trenches Example
=========================

.. literalinclude:: ../../examples/mzi_trench.py
   :language: python
   :linenos:

This example demonstrates:

* Organizing components using ``Cell`` (layers)
* Creating isolation trenches from waveguide layouts
* Adding alignment markers
* Generating G-Code for all layers using ``Device.pgm()``
* Exporting fabrication spreadsheet

**Run it:**

.. code-block:: bash

   python examples/mzi_trench.py

**Output:**

* ``WAVEGUIDES-MARKERS_WG.pgm`` - Waveguide G-Code
* ``WAVEGUIDES-MARKERS_MK.pgm`` - Marker G-Code
* ``TRENCH-LAYER/FARCALL001.pgm`` - Trench G-Code (main farcall file)
* ``TRENCH-LAYER/trenchCol001/`` - Individual trench wall/floor files
* Interactive 3D plot showing all layers
