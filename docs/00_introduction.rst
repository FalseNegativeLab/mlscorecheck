.. raw:: html
    :file: ga4.html

Introduction
============

The purpose
-----------

Performance scores of a machine learning technique (binary/multiclass classification, regression) are reported on a dataset and look suspicious (exceptionally high scores possibly due to a typo, uncommon evaluation methodology, data leakage in preparation, incorrect use of statistics, etc.). With the tools implemented in the package ``mlscorecheck``, one can test if the reported performance scores are consistent with each other and the assumptions on the experimental setup.

Testing is as simple as the following example illustrates. Suppose the accuracy, sensitivity and specificity scores are reported for a binary classification testset consisting of p=100 and n=200 samples. All this information is supplied to the suitable test function and the result shows that inconsistencies were identified: the scores could not be calculated from the confusion matrix of the testset:

.. code-block:: Python

    from mlscorecheck.check.binary import check_1_testset_no_kfold

    result = check_1_testset_no_kfold(testset={'p': 100, 'n': 200},
                                             scores={'acc': 0.9567, 'sens': 0.8545, 'spec': 0.9734},
                                             eps=1e-4)
    result['inconsistency']
    # True

The consistency tests are numerical and **not** statistical: if inconsistencies are identified, it means that either the assumptions on the experimental setup or the reported scores are incorrect.

In more detail
--------------

The evaluation of the performance of machine learning techniques, whether for original theoretical advancements or applications in specific fields, relies heavily on performance scores (https://en.wikipedia.org/wiki/Evaluation_of_binary_classifiers). Although reported performance scores are employed as primary indicators of research value, they often suffer from methodological problems, typos, and insufficient descriptions of experimental settings. These issues contribute to the replication crisis (https://en.wikipedia.org/wiki/Replication_crisis) and ultimately entire fields of research ([RV]_, [EHG]_). Even systematic reviews can suffer from using incomparable performance scores for ranking research papers [RV]_.

In practice, the performance scores cannot take any values independently, the scores reported for the same experiment are constrained by the experimental setup and need to express some internal consistency. For many commonly used experimental setups it is possible to develop numerical techniques to test if the scores could be the outcome of the presumed experiment on the presumed dataset. This package implements such consistency tests for some common experimental setups. We highlight that the developed tests cannot guarantee that the scores are surely calculated by some standards or a presumed evaluation protocol. However, *if the tests fail and inconsistencies are detected, it means that the scores are not calculated by the presumed protocols with certainty*. In this sense, the specificity of the test is 1.0, the inconsistencies being detected are inevitable.

For further information, see the paper: https://doi.org/10.1016/j.neucom.2024.127556 and the preprint describing the methodology: https://arxiv.org/abs/2310.12527

Citation
========

If you use the package, please consider citing the following paper(s) about the package:

.. code-block:: BibTex

    @article{kovacs2024,
        title = {mlscorecheck: Testing the consistency of reported performance scores and experiments in machine learning},
        journal = {Neurocomputing},
        volume = {583},
        pages = {127556},
        year = {2024},
        issn = {0925-2312},
        doi = {https://doi.org/10.1016/j.neucom.2024.127556},
        url = {https://www.sciencedirect.com/science/article/pii/S0925231224003278},
        author = {György Kovács and Attila Fazekas},
        keywords = {Binary classification, Multiclass classification, Regression, Consistency testing, Performance scores, Open source}
    }

and the methodology:

.. code-block:: BibTex

    @misc{fazekas2023testing,
        title={Testing the Consistency of Performance Scores Reported for Binary Classification Problems},
        author={Attila Fazekas and György Kovács},
        year={2023},
        eprint={2310.12527},
        archivePrefix={arXiv},
        primaryClass={cs.LG}
    }

Latest news
===========

* the package has been modernized: it supports Python 3.11 to 3.15 and PuLP 4 (with the HiGHS solver, installed automatically), and the packaging, testing and release pipelines have been renewed;
* the paper describing the package is published in Neurocomputing: https://doi.org/10.1016/j.neucom.2024.127556
* the paper describing the numerical techniques is available as a preprint at: https://arxiv.org/abs/2310.12527
* 10 test bundles including retina image processing datasets, preterm delivery prediction from electrohysterograms and skin lesion classification has been added;
* multiclass and regression tests added.

Installation
============

Requirements
------------

The package supports Python 3.11 and newer. Its requirements, installed automatically, are

* ``numpy``,
* ``scikit-learn``,
* ``pulp`` and ``highspy`` (the linear programming interface and the HiGHS solver; PuLP 4 does not bundle a solver anymore).

The computer algebra components (``mlscorecheck.symbolic``) need ``sympy`` (installed by ``pip install "mlscorecheck[symbolic]"``) or ``sage``. To install ``sage`` in a ``conda`` environment, one needs to add the ``conda-forge`` channel first:

.. code-block:: bash

    conda config --add channels conda-forge
    conda install sage

Installing the package
----------------------

For consistency testing, the package can be installed from the PyPI repository as:

.. code-block:: bash

    pip install mlscorecheck

Development
-----------

The development environment is managed by `uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

    git clone git@github.com:FalseNegativeLab/mlscorecheck.git
    cd mlscorecheck
    uv sync                      # create .venv with the package and all development tools
    uv run pytest -n auto        # run the tests
    uv run ruff check .          # lint
    uv run ruff format .         # format
    uv run mypy                  # type check
    uv run pre-commit install    # run ruff on every commit

Contribution
============

To contribute, please start a discussion in the GitHub repository at https://github.com/FalseNegativeLab/mlscorecheck.
