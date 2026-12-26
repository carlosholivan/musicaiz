# This module uses the functions defined in the
# other `features` submodules to predict features
# from a midi files.


from collections import Counter
from pathlib import Path
from typing import List, Union

from musicaiz._deprecation import warn_deprecated

from .rhythm import (
    get_ioi,
    get_labeled_beat_vector,
    repeated_bars_scores,
)

_STEPS_PER_QUARTER = 4


def predict_time_sig_numerator(files: List[Union[str, Path]]) -> int:
    """
    Predicts the numerator of the time signature from the bars that repeat, with the
    functions of `features.rhythm`.

    The files have to be aligned to a grid, and only their denominator is read. The repeated
    bars are not enough to be sure: in 299 classical pieces the numerator is right in 38%
    of them, and it is a multiple or a divisor (3 instead of 6) in 40% more.

    Parameters
    ----------

    files: List[Union[str, Path]]
        One or more files with the same time signature. Each one can also be a ``Musa``.

    Returns
    -------

    numerator: int
        From 2 to 12.
    """
    from musicaiz.loaders import Musa

    if isinstance(files, (str, Path, Musa)):
        files = [files]
    scores = Counter()
    for file in files:
        musa = file if isinstance(file, Musa) else Musa(file)
        scores.update(_scores(musa))
    if not scores:
        raise ValueError("There are not enough notes.")
    return max(sorted(scores), key=scores.get)


def predic_time_sig_numerator(files: List[Union[str, Path]]) -> int:
    """Deprecated. The old name of `predict_time_sig_numerator`."""
    warn_deprecated("predic_time_sig_numerator()", "predict_time_sig_numerator()")
    return predict_time_sig_numerator(files)


def _scores(musa) -> dict:
    """The score of each numerator in a file."""
    if not musa.bars:
        return {}
    denom = musa.bars[0].time_sig.denom
    beat = 4 * musa.resolution / denom
    # the notes start to count in the first bar that is not a pickup
    lengths = [bar.end_ticks - bar.start_ticks for bar in musa.bars[:2]]
    first = musa.bars[1 if len(lengths) == 2 and lengths[0] < lengths[1] else 0].start_ticks
    steps = max(_STEPS_PER_QUARTER * 4 // denom, 1)
    onsets = {round((n.start_ticks - first) / beat * steps) for n in musa.notes if not n.is_drum and n.start_ticks >= first}
    if len(onsets) < 2:
        return {}
    # the start of the bar counts even if it is a rest. The labels are in steps, and
    # `get_labeled_beat_vector` multiplies them by 8
    iois = get_ioi(sorted(onsets | {0}))
    vector = get_labeled_beat_vector([ioi / 8 for ioi in iois])
    return repeated_bars_scores(vector, steps)
