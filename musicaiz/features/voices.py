"""Separation of the notes in voices, with a small trained model and only with numpy.

The notes are read in order. When some notes start together, a small neural network
says how well each one continues each voice, or if it starts a new one, and the best
assignment of notes to voices is chosen. So a voice is a chain of links between
consecutive notes, as in:

Karystinaios, E., Foscarin, F., & Widmer, G. (2023). Musical voice separation as link
prediction: Modeling a musical perception task as a multi-trajectory tracking problem.
IJCAI, 3866-3874. https://arxiv.org/abs/2304.14848

They predict the links with a graph neural network. Here each link is described with
the principles of voice leading that these papers use, such as the closeness in pitch
and in time, and that voices rarely cross:

Chew, E., & Wu, X. (2004). Separating voices in polyphonic music: A contig mapping
approach. CMMR, 1-20.
McLeod, A., & Steedman, M. (2016). HMM-based voice separation of MIDI performance.
Journal of New Music Research, 45(1), 17-26.

The weights are written by ``scripts/train_voices.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, List, Tuple

import numpy as np

from musicaiz._nn import assignment, load_weights, log_softmax, relu

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note

# all the times are in quarter notes
TOGETHER = 0.05  # notes that start closer than this start together
MEMORY = 16.0  # a voice that has been silent for longer does not continue
AVERAGE = 0.7  # how much of the average pitch of a voice stays after each note
START, END, PITCH = range(3)


class VoiceState:
    """What is known of the voices before some notes start."""

    def __init__(self):
        self.last = np.zeros((0, 3))  # start, end and pitch of the last note of each voice
        self.mean = np.zeros(0)  # moving average of the pitch
        self.length = np.zeros(0)

    def candidates(self, onset: float) -> Tuple[np.ndarray, np.ndarray]:
        """The voices that can continue at this moment, and the pitches that keep sounding in the others."""
        start, end = self.last[:, START], self.last[:, END]
        recent = onset - end < MEMORY
        # legato notes can overlap a bit with the next one
        free = recent & (end <= onset + np.maximum(TOGETHER, (end - start) / 2))
        return np.flatnonzero(free), self.last[recent & ~free, PITCH]

    def add(self, voice: int, note: np.ndarray) -> None:
        if voice == len(self.last):
            self.last = np.vstack([self.last, note])
            self.mean = np.append(self.mean, note[PITCH])
            self.length = np.append(self.length, 1)
        else:
            self.last[voice] = note
            self.mean[voice] = AVERAGE * self.mean[voice] + (1 - AVERAGE) * note[PITCH]
            self.length[voice] += 1

    def features(self, notes: np.ndarray, voices: np.ndarray, sounding: np.ndarray):
        """Description of each link [note, voice, feature], and of each note if it starts a voice [note, feature]."""
        last, mean, length = self.last[voices], self.mean[voices], self.length[voices]
        onset, pitch = notes[:, START].max(), notes[:, PITCH]
        jump = pitch[:, None] - last[None, :, PITCH]
        size = np.minimum(abs(jump), 24)
        gap = np.broadcast_to(onset - last[:, END], size.shape)
        ratio = (notes[:, END] - notes[:, START])[:, None] / (last[:, END] - last[:, START])

        alone = np.zeros((len(notes), 8))
        alone[:, 0] = min(len(sounding), 8) / 4
        alone[:, 1] = min(len(voices), 8) / 4
        alone[:, 2] = min(len(voices) + len(sounding), 8) / 4
        alone[:, 3] = len(notes) / 4
        alone[:, 4] = max(len(notes) - len(voices), 0) / 2
        others = np.concatenate([mean, sounding])
        if len(others):
            alone[:, 7] = (pitch > others.max()) | (pitch < others.min())
        if not len(voices):
            return np.zeros((len(notes), 0, 22)), alone
        alone[:, 5] = size.min(1) / 12
        alone[:, 6] = np.log1p(max(0, gap.min()))

        low, high = np.minimum(pitch[:, None], last[:, PITCH]), np.maximum(pitch[:, None], last[:, PITCH])
        crossed = ((sounding > low[..., None]) & (sounding < high[..., None])).sum(-1)
        rank_note = (pitch[:, None] > pitch).sum(1)[:, None]
        rank_voice = (mean[:, None] > mean).sum(1)[None]
        links = np.stack(np.broadcast_arrays(
            size / 12,
            np.minimum(abs(pitch[:, None] - mean), 24) / 12,
            size <= 2,
            size == 0,
            np.log1p(np.maximum(gap, 0)),
            np.log1p(4 * np.maximum(-gap, 0)),
            abs(gap) < 0.01,
            np.minimum(np.log1p(length), 4) / 4,
            np.minimum(crossed, 4),
            np.minimum(abs(rank_note - rank_voice), 6) / 3,
            (size - size.min(1, keepdims=True)) / 12,  # is there a closer voice for this note?
            (size - size.min(0, keepdims=True)) / 12,  # and a closer note for this voice?
            np.clip(np.log2(ratio), -3, 3) / 3,
            (pitch[:, None] > mean.mean()) != (last[:, PITCH] > mean.mean()),
        ), axis=-1)
        repeated = np.broadcast_to(alone[:, None], (*size.shape, alone.shape[1]))
        return np.concatenate([links, repeated], axis=-1), alone


def onset_groups(notes: np.ndarray) -> Iterator[Tuple[int, int]]:
    """First and last position of the notes that start together. They must be sorted."""
    cuts = [0, *(np.flatnonzero(np.diff(notes[:, START]) > TOGETHER) + 1), len(notes)]
    return zip(cuts, cuts[1:])


def _network(name: str, x: np.ndarray) -> np.ndarray:
    weights, layer = load_weights("voices"), 0
    while f"{name}{layer + 1}.weight" in weights:
        x = relu(x @ weights[f"{name}{layer}.weight"].T + weights[f"{name}{layer}.bias"])
        layer += 1
    return (x @ weights[f"{name}{layer}.weight"].T + weights[f"{name}{layer}.bias"])[..., 0]


def voice_labels(notes: np.ndarray) -> np.ndarray:
    """The voice of each note, given their start, end and pitch, sorted by start. Times are in quarter notes."""
    state, labels = VoiceState(), np.zeros(len(notes), dtype=int)
    for first, last in onset_groups(notes):
        group = notes[first:last]
        voices, sounding = state.candidates(group[:, START].max())
        links, alone = state.features(group, voices, sounding)
        scores = log_softmax(np.concatenate([_network("link", links), _network("new", alone)[:, None]], axis=1))
        # each note has its own column to start a voice
        cost = np.full((len(group), len(voices) + len(group)), 1e6)
        cost[:, :len(voices)] = -scores[:, :-1]
        np.fill_diagonal(cost[:, len(voices):], -scores[:, -1])
        for position, column in enumerate(assignment(cost)):
            voice = voices[column] if column < len(voices) else len(state.last)
            state.add(voice, group[position])
            labels[first + position] = voice
    return labels


def separate_voices(musa: Musa) -> List[List[Note]]:
    """
    Divides the notes in voices, each one with a single note at a time.

    It ignores the tracks and the drums, so it also works when all the voices are in the same track.

    Parameters
    ----------

    musa: Musa

    Returns
    -------

    voices: List[List[Note]]
        The notes of each voice in order. The first voice is the highest one.
    """
    notes = sorted((n for n in musa.notes if not n.is_drum), key=lambda n: (n.start_ticks, n.pitch))
    if not notes:
        return []
    times = np.array([(n.start_ticks, n.end_ticks, n.pitch) for n in notes], dtype=float)
    times[:, :PITCH] /= musa.resolution
    times[:, END] = np.maximum(times[:, END], times[:, START] + 1e-3)
    labels = voice_labels(times)
    voices = [[notes[i] for i in np.flatnonzero(labels == v)] for v in range(labels.max() + 1)]
    return sorted(voices, key=lambda voice: -np.mean([n.pitch for n in voice]))
