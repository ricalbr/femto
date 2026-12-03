Basic Example
=============

.. literalinclude:: ../../examples/base_example.py
   :language: python
   :linenos:

This example demonstrates the fundamental workflow:

1. Define waveguide parameters
2. Create waveguides (straight + MZIs)
3. Create a Device and add waveguides
4. Plot the circuit
5. Export G-Code using PGMCompiler

**Run it:**

.. code-block:: bash

   python examples/base_example.py

**Output:**

* ``MZIs_basic.pgm`` - G-Code file for fabrication
* Interactive 2D plot (Plotly)
