"""
Tokenizers
==========

This module provides methods to encode symbolic music in order to train Sequence models.

The parent class in the EncodeBase class. The tokenizers are:

    - MMMTokenizer: Multi-Track Music Machine tokenizer.


Basic Encoding
--------------

.. autosummary::
    :toctree: generated/

    EncodeBase
    TokenizerArguments


Multi-Track Music Machine
-------------------------

This submodule contains the implementation of the MMM encoding:

[1] Ens, J., & Pasquier, P. (2020).
MMM: Exploring conditional multi-track music generation with the transformer.
arXiv preprint arXiv:2008.06048.

.. autosummary::
    :toctree: generated/

    MMMTokenizerArguments
    MMMTokenizer


REMI and REMI+
--------------

This submodule contains the implementation of the REMI encoding:

[2] Huang, Y. S., & Yang, Y. H. (2020).
Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions.
In Proceedings of the 28th ACM International Conference on Multimedia (pp. 1180-1188).

And REMI+ encoding:

[3] von Rutte, D., Biggio, L., Kilcher, Y. & Hofmann, T. (2023).
FIGARO: Controllable Music Generation using Learned and Expert Features.
ICLR 2023.

.. autosummary::
    :toctree: generated/

    REMITokenizerArguments
    REMITokenizer

Compound Word (CPWord)
--------------

This submodule contains the implementation of the CPWord encoding:

[4] Hsiao, W. Y., Liu, J. Y., Yeh, Y. C & Yang, Y. H. (2021).
Compound Word Transformer: Learning to compose full-song music over dynamic directed hypergraphs.
In Proceedings of the AAAI Conference on Artificial Intelligence (Vol. 35, No. 1, pp. 178-186).

.. autosummary::
    :toctree: generated/

    CPWordTokenizerArguments
    CPWordTokenizer


OctupleMIDI
-----------

This submodule contains the implementation of the OctupleMIDI encoding:

[5] Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021).
MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training.
Findings of ACL-IJCNLP 2021.

.. autosummary::
    :toctree: generated/

    OctupleTokenizerArguments
    OctupleTokenizer


Music Transformer
-----------------

This submodule contains the implementation of the encoding of piano performances of:

[6] Huang, C. Z. A., et al. (2019).
Music Transformer: Generating Music with Long-Term Structure. ICLR 2019.

[7] Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020).
This time with feeling: learning expressive musical performance.
Neural Computing and Applications, 32(4), 955-967.

.. autosummary::
    :toctree: generated/

    MusicTransformerTokenizerArguments
    MusicTransformerTokenizer


Anticipatory Music Transformer
------------------------------

This submodule contains the implementation of the arrival-time encoding of:

[8] Thickstun, J., Hall, D., Donahue, C., & Liang, P. (2024).
Anticipatory Music Transformer. Transactions on Machine Learning Research.

.. autosummary::
    :toctree: generated/

    AnticipationTokenizerArguments
    AnticipationTokenizer


BEAT
----

This submodule contains the implementation of the BEAT encoding:

[9] Qian, L., et al. (2026).
BEAT: Tokenizing and Generating Symbolic Music by Uniform Temporal Steps. ICML 2026.

.. autosummary::
    :toctree: generated/

    BeatTokenizerArguments
    BeatTokenizer


Agogic
------

This submodule contains the implementation of the Performance-timed Music Tokens of:

[10] Chen, J., et al. (2026).
Agogic: Performance-Timed Music Tokens for LLM-Native Text-to-Symbolic-Music Generation.
arXiv preprint arXiv:2608.03999.

.. autosummary::
    :toctree: generated/

    AgogicTokenizerArguments
    AgogicTokenizer


Trained tokenizers
------------------

A vocabulary learned from music with byte pair encoding, which was proposed for symbolic music in:

[11] Fradet, N., Gutowski, N., Chhel, F., & Briot, J.-P. (2023).
Byte Pair Encoding for Symbolic Music. EMNLP 2023.

.. autosummary::
    :toctree: generated/

    train_tokenizer
    TrainedTokenizer
"""

from enum import Enum

from .encoder import (
    EncodeBase,
    TokenizerArguments,
)
from .mmm import (
    MMMTokenizer,
    MMMTokenizerArguments,
)
from .remi import (
    REMITokenizer,
    REMITokenizerArguments,
)
from .cpword import (
    CPWordTokenizerArguments,
    CPWordTokenizer,
)
from .octuple import (
    OctupleTokenizerArguments,
    OctupleTokenizer,
)
from .music_transformer import (
    MusicTransformerTokenizerArguments,
    MusicTransformerTokenizer,
)
from .anticipation import (
    AnticipationTokenizerArguments,
    AnticipationTokenizer,
)
from .beat import (
    BeatTokenizerArguments,
    BeatTokenizer,
)
from .agogic import (
    AgogicTokenizerArguments,
    AgogicTokenizer,
)
from .one_hot import (
    OneHot,
)
from .trained import (
    TrainedTokenizer,
    train_tokenizer,
)


TOKENIZER_ARGUMENTS = [
    MMMTokenizerArguments,
    REMITokenizerArguments,
    CPWordTokenizerArguments,
    OctupleTokenizerArguments,
    MusicTransformerTokenizerArguments,
    AnticipationTokenizerArguments,
    BeatTokenizerArguments,
    AgogicTokenizerArguments,
]


# the tokenizer that corresponds to each arguments class
TOKENIZERS = {
    MMMTokenizerArguments: MMMTokenizer,
    REMITokenizerArguments: REMITokenizer,
    CPWordTokenizerArguments: CPWordTokenizer,
    OctupleTokenizerArguments: OctupleTokenizer,
    MusicTransformerTokenizerArguments: MusicTransformerTokenizer,
    AnticipationTokenizerArguments: AnticipationTokenizer,
    BeatTokenizerArguments: BeatTokenizer,
    AgogicTokenizerArguments: AgogicTokenizer,
}


class Tokenizers(Enum):
    MULTI_TRACK_MUSIC_MACHINE = ("MMM", MMMTokenizerArguments)
    REMI = ("REMI", REMITokenizerArguments)
    CPWORD = ("CPWORD", CPWordTokenizerArguments)
    OCTUPLE = ("OCTUPLE", OctupleTokenizerArguments)
    MUSIC_TRANSFORMER = ("MUSIC_TRANSFORMER", MusicTransformerTokenizerArguments)
    ANTICIPATION = ("ANTICIPATION", AnticipationTokenizerArguments)
    BEAT = ("BEAT", BeatTokenizerArguments)
    AGOGIC = ("AGOGIC", AgogicTokenizerArguments)

    @property
    def name(self):
        return self.value[0]
    
    @property
    def arg(self):
        return self.value[1]

    @staticmethod
    def names():
        return [t.value[0] for t in Tokenizers.__members__.values()]

    @staticmethod    
    def args():
        return [t.value[1] for t in Tokenizers.__members__.values()]


__all__ = [
    "EncodeBase",
    "TokenizerArguments",
    "TOKENIZER_ARGUMENTS",
    "TOKENIZERS",
    "Tokenizers",
    "MMMTokenizerArguments",
    "MMMTokenizer",
    "REMITokenizerArguments",
    "REMITokenizer",
    "CPWordTokenizerArguments",
    "CPWordTokenizer",
    "OctupleTokenizerArguments",
    "OctupleTokenizer",
    "MusicTransformerTokenizerArguments",
    "MusicTransformerTokenizer",
    "AnticipationTokenizerArguments",
    "AnticipationTokenizer",
    "BeatTokenizerArguments",
    "BeatTokenizer",
    "AgogicTokenizerArguments",
    "AgogicTokenizer",
    "OneHot",
    "TrainedTokenizer",
    "train_tokenizer",
]
