"""
This module contains the implementation of the paper:

[1] Roig, C., Tardón, L. J., Barbancho, I., & Barbancho, A. M. (2014).
Automatic melody composition based on a probabilistic model of music
style and harmonic rules. Knowledge-Based Systems, 71, 419-434.
http://dx.doi.org/10.1016/j.knosys.2014.08.018

The implementation follows the paper method to predict rhythmic patterns.
This module contains:
1. Tempo (or bpm) estimation
    - get IOIs with `get_ioi` method.
    - get error ej
2. Time signature estimation
    - get the labeled beat vector (or IOI') from IOIs with `get_labeled_beat_vector`
    - get the Bar Split Vectors (BSV) for each beat (k in the paper) with `get_split_bar_vector`.
        k goes from 2 to 12 which are the most-common time_sig numerators.
    - compute the RSSM with each BSV with `compute_rhythm_self_similarity_matrix`.
    - get the time_sig numerator which will be the RSSM with the highest repeated
        bar instances.
    - see `predict_time_sig_numerator` in `features.predict_midi`.

It also contains the syncopation of:

[2] Longuet-Higgins, H. C., & Lee, C. S. (1984).
The rhythmic interpretation of monophonic music. Music Perception, 1(4), 424-441.
https://online.ucpress.edu/mp/article-abstract/1/4/424/46430
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Dict

import numpy as np

from musicaiz._optional import LazyModule
from musicaiz.structure import Note
from musicaiz.rhythm import (
    SymbolicNoteLengths,
    NoteLengths,
)
from musicaiz.features.pitch import (
    _plot_transition_matrix,
    _build_class_transition_dict,
    _note_classes,
)

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.rhythm import TimeSignature

plt = LazyModule("matplotlib.pyplot", "plots")


def get_start_sec(notes: List[Note]) -> List[Note]:
    """Extracts the time start of the notes in a notes sequence.
    
    Parameters
    ----------

    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.
    
    """
    all_note_on = []
    for note in notes:
        all_note_on.append(note.start_sec)
    all_note_on.sort()
    return all_note_on


def _delete_duplicates(
    all_note_on: List[Note]
) -> List[Note]:
    clean_list = list(dict.fromkeys(all_note_on))
    return clean_list


def get_ioi(
    all_note_on: List[Note],
    delete_overlap: bool = True
) -> List[Note]:
    """get ioi of a list of time start values"""

    if delete_overlap:
        all_note_on = _delete_duplicates(all_note_on)
    iois = []
    for i in range(len(all_note_on)):
        if i == 0:
            continue
        difference = all_note_on[i] - all_note_on[i - 1]
        iois.append(difference)
    return iois


def get_labeled_beat_vector(
    iois: List[float]
) -> List[int]:

    """
    Convert IOI to the labeled beat vector (or IOI')

    Example:
        IOI = [0.5, 0.375, 0.125] IOI' = [4, 4, 4, 4, 3, 3, 3, 1] eq(2) paper

    Parameters
    ----------

    iois: List[float]
        the IOIs which is a vector of IOI values in seconds (floats).

    Returns
    -------
    labeled_beat_vector: List[int]
        the IOI' vector that contains the beats and its values.
    """
    # A whole note (1) has 8 8th notes
    aux = [round(element * 8) for element in iois]
    labeled_beat_vector = []
    for note in aux:
        for i in range(0, note, 1):
            labeled_beat_vector.append(int(note))
    return labeled_beat_vector


def _split_labeled_beat_vector(
    labeled_beat_vector: List[int],
    beat_value: int
) -> List[List[int]]:

    """
    This function computes the Bar Split Vector for a given beat length value.
    Splits the labeled beat vector in measures with the beat
    value that corresponds to the beat or tactus (time_sig numerator).

    Parameters
    ----------

    labeled_beat_vector: List[int]
        the IOI' vector that contains the beats and its values.

    beat_value: int
        the note length value corresponding to a beat (time_sig numerator).
        This value is the paper `k` parameter which goes from 2 to 12 (common values).

    Returns
    -------

    splitted_vector: List[List[int]]
        the Bar Split Vector (BSV).
    """
    # if k (the beat value) is higher than the labeled_beat_vector length,
    # we can't split it so we won't split it
    if len(labeled_beat_vector) < beat_value:
        return labeled_beat_vector

    # split the labeled beat vector
    splitted_vector = []
    for k in range(0, len(labeled_beat_vector), beat_value):
        split = labeled_beat_vector[k:k + beat_value]
        splitted_vector.append(split)
    return splitted_vector


def compute_rhythm_self_similarity_matrix(
    splitted_beat_vector: List[List[int]],
) -> np.array:
    """
    This function computes the Rhythm Self-Similarity Matrix (RMSS).

    Parameters
    ----------

    splitted_beat_vector: List[List[int]]
        the splitted IOI' vector in bars.

    Returns
    -------

    rmss: np.array
        the Rhythm Self-Similarity Matrix
    """

    rmss = np.zeros(shape=(len(splitted_beat_vector), len(splitted_beat_vector)))
    for i, val_i in enumerate(splitted_beat_vector):
        for j, val_j in enumerate(splitted_beat_vector):
            if val_i == val_j:
                rmss[i, j] = 0
            else:
                rmss[i, j] = 1
    return rmss


def plot_rmss(
    rmss: np.array,
    k: Optional[int] = None,
    save: bool = True,
    filename: str = "rmss",
):
    plt.title(f"RMSS k={k}")
    plt.imshow(rmss, origin="lower")
    if save:
        plt.savefig(filename + ".png")
    plt.show()


# numerators of the time signatures that are compared, from 2 to 12
TIME_SIG_NUMERATORS = list(range(2, 13))


def compute_all_rmss(
    labeled_beat_vector: List[int],
    beat_length: int = 1,
) -> List[np.array]:
    """
    This function computes all the RMSS for the time_sig numerators
    (k) from 2 to 12. To choose one of them, see `select_time_sig_numerator`.

    Parameters
    ----------

    labeled_beat_vector: List[int]
        the IOI' vector that contains the beats and its values.

    beat_length: int
        the number of items of the IOI' vector in each beat.

    Returns
    -------

    all_rmss: List[np.array]
        one matrix per numerator.
    """
    return [
        compute_rhythm_self_similarity_matrix(_split_labeled_beat_vector(labeled_beat_vector, k * beat_length))
        for k in TIME_SIG_NUMERATORS
    ]


def repeated_bars_scores(labeled_beat_vector: List[int], beat_length: int = 1) -> Dict[int, float]:
    """
    How much the bars repeat with each time signature numerator (k), from 2 to 12.

    The score is the ratio of pairs of equal bars. Short bars repeat more by chance, so
    the average ratio of the bars that start in the other beats is subtracted.

    Parameters
    ----------

    labeled_beat_vector: List[int]
        the IOI' vector that contains the beats and its values. It starts with a bar.

    beat_length: int
        the number of items of the IOI' vector in each beat.

    Returns
    -------

    scores: Dict[int, float]
        the score of each numerator.
    """
    def equal_pairs(k: int, first_beat: int) -> float:
        vector, length = labeled_beat_vector[first_beat * beat_length:], k * beat_length
        n_bars = len(vector) // length
        if n_bars < 2:
            return 0.0
        bars = Counter(tuple(vector[i * length:(i + 1) * length]) for i in range(n_bars))
        return sum(n * (n - 1) for n in bars.values()) / (n_bars * (n_bars - 1))

    return {
        k: equal_pairs(k, 0) - float(np.mean([equal_pairs(k, beat) for beat in range(1, k)]))
        for k in TIME_SIG_NUMERATORS
    }


def select_time_sig_numerator(labeled_beat_vector: List[int], beat_length: int = 1) -> int:
    """
    The time signature numerator (k) whose bars repeat the most. See `repeated_bars_scores`.

    Parameters
    ----------

    labeled_beat_vector: List[int]
        the IOI' vector that contains the beats and its values. It starts with a bar.

    beat_length: int
        the number of items of the IOI' vector in each beat.
    """
    scores = repeated_bars_scores(labeled_beat_vector, beat_length)
    return max(scores, key=scores.get)


@dataclass
class Syncopation:
    """A note that starts in a weak position and lasts, or is followed by a rest, over a stronger one."""
    tick: int
    sec: float
    bar: int
    strength: int  # difference between the metrical levels of the two positions


def metrical_weights(time_sig: TimeSignature, subdivision: int = 16) -> List[int]:
    """
    The metrical weight of each subdivision of a bar: 0 in the downbeat, and one less in
    each lower level of the bar.

    Parameters
    ----------

    time_sig: TimeSignature
        the time signature of the bar. The numerators 6, 9 and 12 have groups of 3.

    subdivision: int
        the subdivisions in a whole note: 8 for eighth notes, 16 for sixteenth notes...

    Examples
    --------

    >>> from musicaiz.rhythm import TimeSignature
    >>> metrical_weights(TimeSignature("4/4"), subdivision=8)
    [0, -3, -2, -3, -1, -3, -2, -3]
    >>> metrical_weights(TimeSignature("6/8"), subdivision=8)
    [0, -2, -2, -1, -2, -2]
    """
    num, denom = time_sig.num, time_sig.denom
    if subdivision % denom:
        raise ValueError(f"The subdivision {subdivision} does not divide the beats of {num}/{denom}.")
    compound = num > 3 and num % 3 == 0
    levels = _prime_factors(num // 3 if compound else num) + [3] * compound + _prime_factors(subdivision // denom)
    steps = num * subdivision // denom
    weights, length = [0] * steps, steps
    for level, factor in enumerate(levels, 1):
        weights = [w if i % length == 0 else -level for i, w in enumerate(weights)]
        length //= factor
    return weights


def _prime_factors(n: int) -> List[int]:
    factors, factor = [], 2
    while n > 1:
        while n % factor == 0:
            factors.append(factor)
            n //= factor
        factor += 1
    return factors


def get_syncopations(
    musa: Musa,
    instrument_idx: Optional[int] = None,
    subdivision: int = 16,
) -> List[Syncopation]:
    """
    Finds the syncopations of a piece with the method of [2].

    A note is syncopated if there is a stronger position before the next note. That is, if the
    stronger position has a rest or the note itself, that is held. The strength is the difference
    between the weights of both positions.

    [2] is about melodies, so in a polyphonic instrument the notes that start together count as one.

    Parameters
    ----------

    musa: Musa
        The piece.

    instrument_idx: Optional[int]
        The instrument. By default, all the notes that are not drums are taken together.

    subdivision: int
        The notes are rounded to these subdivisions of a whole note. With triplets the result
        is not reliable, because they are rounded too.

    Returns
    -------

    syncopations: List[Syncopation]
        The syncopated notes in order. The last note is never syncopated.
    """
    notes = [
        n for n in musa.notes
        if (n.instrument_idx == instrument_idx if instrument_idx is not None else not n.is_drum)
    ]
    # weights of all the subdivisions of the piece, and the position where each bar starts
    weights, first = [], []
    for bar in musa.bars:
        bar_weights = metrical_weights(bar.time_sig, max(subdivision, bar.time_sig.denom))
        length = round((bar.end_ticks - bar.start_ticks) / _step_ticks(bar, subdivision))
        first.append(len(weights))
        # an incomplete bar is the end of a whole one, like a pickup
        weights.extend(bar_weights[-length:] if 0 < length < len(bar_weights) else bar_weights)

    onsets = {}
    for note in notes:
        bar = musa.bars[note.bar_idx]
        position = first[note.bar_idx] + round((note.start_ticks - bar.start_ticks) / _step_ticks(bar, subdivision))
        onsets.setdefault(position, note)
    positions = sorted(onsets)
    syncopations = []
    for position, following in zip(positions, positions[1:]):
        strongest = max(weights[position + 1:following], default=weights[position])
        if strongest > weights[position]:
            note = onsets[position]
            syncopations.append(
                Syncopation(note.start_ticks, note.start_sec, note.bar_idx, strongest - weights[position])
            )
    return syncopations


def _step_ticks(bar, subdivision: int) -> float:
    return 4 * bar.resolution / max(subdivision, bar.time_sig.denom)


def syncopation_per_bar(
    musa: Musa,
    instrument_idx: Optional[int] = None,
    subdivision: int = 16,
) -> List[int]:
    """
    The sum of the strengths of the syncopations that start in each bar. It is 0 in a bar
    without syncopations. The parameters are the ones of `get_syncopations`.
    """
    bars = [0] * len(musa.bars)
    for syncopation in get_syncopations(musa, instrument_idx, subdivision):
        bars[syncopation.bar] += syncopation.strength
    return bars


def get_symbolic_length_classes(notes: List[Note]) -> Dict[str, int]:
    """Counts the total number of different note (`NoteClassBase`) classes.
    
    Parameters
    ----------
    
    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.
    
    """
    note_classes = _note_classes(notes, feature="note_length")
    return note_classes


def note_length_histogram(notes: List[Note]) -> np.array:
    """Uses `get_note_classes` to build a 1D list vector of 12 dimensions
    in which each element represents the counts of each note name in the
    chromatic scale of 12 notes.
    
    Parameters
    ----------
    
    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.
    
    """
    note_classes = get_symbolic_length_classes(notes)
    # we take into account triplets here. If we didn't take them into account
    # they'll just be zeros at the end of the list
    all_lengths = list(NoteLengths.get_note_ticks_mapping(True))
    note_length_hist = np.zeros(len(all_lengths), dtype=int)
    for k, v in note_classes.items():
        note_pos = all_lengths.index(k)
        note_length_hist[note_pos] = v
    return note_length_hist


def note_length_transition_matrix(
    notes: List[Note],
) -> np.array:
    """Computes the Note Length Transition MAtrix (NLTM) of a list of Note objects.
    
    Parameters
    ----------
    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.
    
    Returns
    -------
    
    
    """
    note_length_dict = _build_class_transition_dict(notes, feature="note_length")
    note_lengths = NoteLengths.get_note_ticks_mapping(True)
    nltm = np.zeros(shape=(len(note_lengths.values()), len(note_lengths.values())))
    for key, val in note_length_dict.items():
        prev_note, next_note = key.split("-")[0].upper(), key.split("-")[1].upper()
        for i, note_length in enumerate(list(note_lengths.keys())):
            if prev_note == note_length:
                prev_note_pos = i
            if next_note == note_length:
                next_note_pos = i
        nltm[prev_note_pos, next_note_pos] = val
    return nltm


def plot_note_length_transition_matrix(nltm: np.array):
    """Take into account that if you generated a NLTM with triplets = False
    then the triplet argument in this function will also be False."""
    # In case the NLTM was populated without taking into acocount triplets,
    # we remove them from the plot labels to let the labels len = matrix shape
    labels_dict = list(SymbolicNoteLengths.__members__.values())
    labels = [d.value for d in labels_dict]
    if len(labels) != nltm.shape[0]:
        raise ValueError("Labels len is not equal to the NLTM shape.")
    plt.rcParams['font.sans-serif'] = ['Segoe UI Symbol','simHei','Arial','sans-serif']
    _plot_transition_matrix(nltm, labels)
