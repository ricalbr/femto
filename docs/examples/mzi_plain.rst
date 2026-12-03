MZI Plain Example
=================

.. literalinclude:: ../../examples/mzi_plain.py
   :language: python
   :linenos:

This example demonstrates:

* Multiscan waveguide parameters
* MZI creation with sinusoidal bends
* Using ``Device.pgm()`` for automatic G-Code generation
* Using ``PGMCompiler`` for custom G-Code export

**Run it:**

.. code-block:: bash

   python examples/mzi_plain.py

**Output:**

* ``MZI_multiscan.pgm`` - G-Code file
* Interactive 3D plot (Plotly)
