.. _install:

Install
=======

Supported Platforms
-------------------

Falkon can be used on CPU only on all major platforms. 
GPU acceleration is available on Nvidia GPUs through CUDA.

Prerequisites
-------------

PyTorch and CUDA
~~~~~~~~~~~~~~~~
Falkon depends on PyTorch, and on the NVIDIA Toolkit (for NVIDIA GPU support) which is usually installed
alongside PyTorch.
PyTorch can be installed in several ways by following the instructions at `Install PyTorch <https://pytorch.org/get-started/locally/>`__.
If GPU support is desired, make sure that PyTorch CUDA bindings are working:

.. code-block:: python

    import torch
    assert torch.cuda.is_available()


Installing
----------

Falkon can be installed from pypi

    .. code-block:: bash

      $ pip install falkon


Installing Falkon with CUDA support also requires two cuda-binding packages which can be
installed as extras, depending on the current CUDA version you have installed:
use 

    .. code-block:: bash

      $ pip install falkon[cu12]

if you have CUDA 12 installed and

    .. code-block:: bash

      $ pip install falkon[cu13]
  
if you have CUDA 13 installed.

.. note:: Falkon pre v0.10.0 required a C++ compiled extension. 
  Installing old versions required having a properly configured CUDA toolkit installed,
  compatible with the available PyTorch version.


Testing the installation
------------------------

To check that everything works correctly you can follow the `Kernel ridge regression <examples/falkon_regression_tutorial.ipynb>`_ notebook.



Development
-----------

For development purposes the library should be installed in editable mode (i.e. `pip install -e .` from the
falkon directory.

To build the documentation go into the `doc` directory and run `make html`.
