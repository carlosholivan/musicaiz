Models
======

A GPT model to generate music, in PyTorch. It needs ``pip install "musicaiz[models]"``, and it is meant as a starting
point, not as a trained model that is ready to use.

.. currentmodule:: musicaiz.models.transformer_composers

Configurations
--------------

.. autosummary::
    :toctree: generated/

    GPTConfigs
    TrainConfigs

Dataloaders
-----------

.. autosummary::
    :toctree: generated/

    build_torch_loaders
    get_vocabulary

Model
-----

.. autosummary::
    :toctree: generated/

    self_attention
    MultiheadAttention
    PositionalEncoding
    Embedding
    ResidualConnection
    FeedForward
    Decoder
    GPT2

Train
-----

.. autosummary::
    :toctree: generated/

    train

Generation
----------

.. autosummary::
    :toctree: generated/

    sample_sequence
