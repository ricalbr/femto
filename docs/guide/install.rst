Installation guide
==================

``femto`` can be installed using ``pip``.

As a first step, check that you have a working Python with ``pip`` installed by running the following command:

.. code-block:: powershell

    python -m pip --version
..

If ``pip`` is not installed in the system, follow this
`installation guide <https://pip.pypa.io/en/stable/installation/>`_.

****

The preferred way to install the package is using a virtual environment. In Python this can be done using several tools such as virtualenv_ or conda_.

.. _virtualenv:

virtualenv
~~~~~~~~~~

``virtualenv`` has to be installed from ``pip``.

.. code-block:: powershell

    pip install virtualenv
..

Create a new virtual environment named ``femto_venv`` using

.. code-block:: powershell

    virtualenv femto_venv
..

Finally, activate the virtual environment

.. code-block:: powershell

    .\femto_venv\Scripts\activate
..

Check that Python is correctly activated using the command

.. code-block:: powershell

    Get-Command python | fl *
..

The ``python.exe`` executable should be inside the ``.\femto_venv\Scripts`` directory.


.. _conda:

conda/miniconda/Anaconda
~~~~~~~~~~~~~~~~~~~~~~~~

Open the conda/Anaconda prompt and type the following commands

- Update the conda manager:

.. code-block:: bash

    conda update conda
..

- Create a virtual environment:

.. code-block:: bash

    conda create --name femto python=3.11
..

.. note::

    ``femto`` supports all versions of Python from 3.11.

- Activate the environment:

.. code-block:: bash

    conda activate femto
..

****

Once the virtual environment is set up, simply install the packages (and its dependencies) with this command:

.. code-block:: bash

    pip install git+https://github.com/ricalbr/femto.git
..

**Install from source (for development)**

If you want to contribute or modify the code:

.. code-block:: bash

    git clone https://github.com/ricalbr/femto.git
    cd femto
    pip install -e .[dev]
..

This installs the package in editable mode with development dependencies (pytest, black, mypy, pre-commit).

**Dependencies**

The following packages are automatically installed:

* ``numpy`` >= 1.24 - Numerical computations
* ``scipy`` >= 1.10 - Scientific computing (interpolation, integration, special functions)
* ``attrs`` >= 23.0 - Class decorators for data classes
* ``plotly`` >= 5.15 - Interactive plotting
* ``shapely`` >= 2.0 - Geometric operations for trenches
* ``largestinteriorrectangle`` >= 0.1 - Largest inscribed rectangle for trench filling
* ``dill`` >= 0.3 - Serialization for object export/import
* ``openpyxl`` >= 3.1 - Excel spreadsheet generation
* ``addict`` >= 2.4 - Dictionary with attribute access (for examples)

**Optional Dependencies**

* ``matplotlib`` - For standalone plotting in examples
* ``pillow`` - For raster image support (``femto.rasterimage``)

**Verifying Installation**

Test that ``femto`` is installed correctly:

.. code-block:: bash

    python -c "import femto; print(femto.__version__)"
..

Or run the basic example:

.. code-block:: bash

    python examples/base_example.py
..

This should generate ``MZIs_basic.pgm`` and display a 2D plot of the circuit.

**Troubleshooting**

* **Import errors**: Ensure you're in the activated virtual environment
* **Plotly not showing**: In headless environments, use ``circuit.plot2d(save=True)`` to save as HTML
* **Missing ``shapely``**: On Linux, may require ``libgeos``: ``apt-get install libgeos-dev``
* **Pre-commit hooks**: Run ``pre-commit install`` after cloning for development