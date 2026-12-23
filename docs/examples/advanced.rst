Advanced Example
================

.. literalinclude:: ../../examples/advanced_example.py
   :language: python
   :linenos:

This example demonstrates:

* **Nasu waveguides** for mode-size conversion (fan-in/fan-out)
* **Custom spline curves** with derivative control
* **3D waveguide bridges** (crossings) using ``spline_bridge``
* **Marker text** and ablation patterns
* **Cell-based organization** for complex circuits

**Run it:**

.. code-block:: bash

   python examples/advanced_example.py

**Output:**

* ``WAVEGUIDES_WG.pgm`` - Standard waveguide G-Code
* ``NASU_WAVEGUIDES_NASU.pgm`` - Nasu waveguide G-Code
* ``MARKERS_MK.pgm`` - Marker G-Code
* Interactive 2D and 3D plots
