=========
kiloJoule
=========

kiloJoule is a Python package for engineering calculations with units,
with a focus on thermodynamics, fluid mechanics and heat transfer. It is
written for scripts and Jupyter notebooks that solve specific problems, so
simple syntax and readable output come before speed.

- Thermodynamic properties through one consistent interface: CoolProp for
  real fluids and NASA's fits for ideal gases, for any substance named in
  kiloJoule's registry.
- Units, from the Pint library, as part of every calculation.
- Variable names as in mechanical engineering textbooks.
- ``%%showcalc`` displays a notebook cell's calculations as typeset
  equations, with the numbers substituted.
- Grading rubrics written into solution notebooks, and tools to grade a
  class with them (:doc:`rubrics`, :doc:`grading`).
- Student versions of solution notebooks, from the cells marked for
  students (:doc:`assignments`).

Installation
============

kiloJoule needs Python 3.14 or later.

.. code-block:: bash

   pip install kilojoule

The `kilojoule-notebooks <https://github.com/johnfmaddox/kilojoule-notebooks>`_
repository has detailed installation and usage instructions, with example
notebooks.

.. toctree::
   :maxdepth: 1
   :caption: Guides

   State and process tables <tables>
   Substances <substances>
   Property conventions <conventions>
   Combustion tables <combustion-tables>
   Property names <property-names>
   Heat-transfer properties <heat-transfer-properties>
   Formulas <formulas>
   Formula sets <formulas/index>
   VS Code extension <editor>
   In a browser <lite>
   Settings files <settings>
   Conduction on a grid <conduction>
   Radiation in an enclosure <radiation>
   Sources <sources>
   Solving equations <solver>
   Matrices and vectors <matrices>
   Optimizing a design <optimizer>
   Figures <figures>
   Styles by role <styles>
   Grading rubrics <rubrics>
   Grading from a folder <grading>
   Student versions <assignments>
   Course files <course-files>
   Checking and turning in homework <homework>
   Problem banks <problems>
   Migrating notebooks <migrating>

.. toctree::
   :maxdepth: 1
   :caption: Reference

   Module reference <api/modules>
   Changelog <changelog>

.. toctree::
   :maxdepth: 1
   :caption: Project

   Roadmap to 1.0 <roadmap>
   Authors <authors>
   License <license>

Indices
=======

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
