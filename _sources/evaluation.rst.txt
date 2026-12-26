Evaluation
==========

Statistics to compare two sets of pieces. See :doc:`guide/evaluate`.

.. automodule:: musicaiz.evaluation
    :no-members:

.. currentmodule:: musicaiz.evaluation

.. autosummary::
    :toctree: generated/

    evaluate
    compare
    describe
    Report
    Result

The older module
----------------

.. deprecated:: 1.0.0
    It will be removed in version 2.0. Use :func:`musicaiz.evaluate`.

.. currentmodule:: musicaiz.eval

.. autosummary::
    :toctree: generated/

    PitchMeasures
    RhythmMeasures
    get_all_dataset_measures
    get_average_dataset_measures
    get_eval_measures
    euclidean_distance
    get_distribution
    compute_overlapped_area
    compute_kld
    compute_oa_kld
    plot_measures
    model_features_violinplot
