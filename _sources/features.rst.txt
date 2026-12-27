Features
========

Segmentation, see :doc:`guide/segments`, and descriptors of pitch, rhythm and harmony. The papers behind them are in
:doc:`citing`.

.. currentmodule:: musicaiz.features

Pitch
-----

.. autosummary::
    :toctree: generated/

    get_highest_lowest_pitches
    get_pitch_range
    get_note_density
    polyphonic_rate
    get_pitch_classes
    get_note_classes
    pitch_counts
    get_last_note_class
    pitch_class_histogram
    pitch_class_transition_matrix
    plot_pitch_class_transition_matrix
    average_pitch_interval

Harmony
-------

.. autosummary::
    :toctree: generated/

    get_chord_type_from_note_seq
    get_intervals_note_seq
    predict_chords
    get_chord_inversion
    predict_scales_degrees
    predict_possible_progressions
    predict_progression
    get_harmonic_density

Rhythm
------

.. autosummary::
    :toctree: generated/

    get_start_sec
    get_ioi
    get_labeled_beat_vector
    compute_rhythm_self_similarity_matrix
    plot_rmss
    compute_all_rmss
    select_time_sig_numerator
    predict_time_sig_numerator
    metrical_weights
    get_syncopations
    syncopation_per_bar
    get_symbolic_length_classes
    note_length_histogram
    note_length_transition_matrix
    plot_note_length_transition_matrix

Self-Similarity Matrices
------------------------

.. autosummary::
    :toctree: generated/

    compute_ssm
    self_similarity_louie
    self_similarity_single_measure
    self_similarity_measures
    plot_ssm
    binarize_self_similarity_matrix
    feature_vector
    get_novelty_func
    get_segment_boundaries
    plot_novelty_from_ssm

Graphs
------

.. autosummary::
    :toctree: generated/

    musa_to_graph
    plot_graph

Form or Structure
-----------------

.. autosummary::
    :toctree: generated/

    segment
    Segmentation
    Segment
    PeltArgs
    find_motifs
    Motif
    StructurePrediction

Difficulty
----------

See :doc:`guide/difficulty`.

.. autosummary::
    :toctree: generated/

    find_difficulty
    Difficulty
    PartDifficulty

Voices, fugues and melody
-------------------------

See :doc:`guide/voices` and :doc:`guide/fugues`.

.. autosummary::
    :toctree: generated/

    separate_voices
    find_fugue
    Fugue
    Occurrence
    find_melody

Tension, names and features of the notes
----------------------------------------

See :doc:`guide/load` and :doc:`guide/harmony`.

.. autosummary::
    :toctree: generated/

    tonal_tension
    spell
    estimate_spelling
    note_features
