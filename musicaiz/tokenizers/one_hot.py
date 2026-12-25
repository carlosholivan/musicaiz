"""

    OneHot.one_hot
    OneHot.notes_to_one_hot

"""
import numpy as np
from typing import List


# Our modules
from musicaiz.structure import Note


class OneHot:

    """
    Pianorolls as arrays, with one row per pitch and one column per time step.
    """

    @staticmethod
    def one_hot(
        notes: List[Note],
        min_pitch: int = 0,
        max_pitch: int = 127,
        time_axis: str = "ticks",
        step: float = 10,
        vel_one_hot: bool = True,
    ) -> np.array:

        """
        Each pitch from `min_pitch` to `max_pitch` has a value of 0
        (if the pitch value is not being played in the current time step) or its
        velocity (if the pitch value is being played in the current time step)

        Parameters
        ----------

        notes: List[Note]
            The notes. The ones out of the range of pitches are left out.

        min_pitch, max_pitch: int
            The first and the last pitch, both included.

        time_axis: str
            ``ticks`` or ``seconds``.

        step: float
            The length of each time step, in ticks or in seconds. A note is in the
            steps that start while it sounds, and at least in one.

        vel_one_hot: bool
            If ``False``, the value of the notes is 1 instead of their velocity.

        Returns
        -------

        one_hot: np.array [shape=(max_pitch - min_pitch + 1, n_steps)]

        Raises
        ------
        ValueError
            if the time axis is not valid or if the step is not positive.

        Examples
        --------

        >>> import musicaiz
        >>> musa = musicaiz.load("song.mid")
        >>> pianoroll = OneHot.one_hot(musa.notes, time_axis="seconds", step=0.05)
        """
        n_steps = OneHot._n_steps(notes, time_axis, step)
        one_hot = np.zeros((max_pitch - min_pitch + 1, n_steps))
        for note in notes:
            if min_pitch <= note.pitch <= max_pitch:
                start, end = OneHot._times(note, time_axis)
                first = int(np.ceil(start / step - 1e-9))
                last = max(int(np.ceil(end / step - 1e-9)), first + 1)
                row = one_hot[note.pitch - min_pitch, first:last]
                # if a pitch is repeated, the loudest note
                np.maximum(row, note.velocity if vel_one_hot else 1, out=row)
        return one_hot

    @staticmethod
    def notes_to_one_hot(
        notes: List[Note],
        min_pitch: int = 0,
        max_pitch: int = 127,
        time_axis: str = "ticks",
        step: float = 10,
        vel_one_hot: bool = True,
    ) -> np.array:
        """Same as before but each instrument in the 3rd axis, sorted by their index.
        The shape is (n_pitches, n_steps, n_instruments)."""
        n_steps = OneHot._n_steps(notes, time_axis, step)
        instruments = sorted({note.instrument_idx or 0 for note in notes})
        tensor = np.zeros((max_pitch - min_pitch + 1, n_steps, len(instruments)))
        for i, instrument in enumerate(instruments):
            own = [note for note in notes if (note.instrument_idx or 0) == instrument]
            one_hot = OneHot.one_hot(own, min_pitch, max_pitch, time_axis, step, vel_one_hot)
            tensor[:, :one_hot.shape[1], i] = one_hot
        return tensor

    @staticmethod
    def _times(note: Note, time_axis: str):
        if time_axis == "ticks":
            return note.start_ticks, note.end_ticks
        return note.start_sec, note.end_sec

    @staticmethod
    def _n_steps(notes: List[Note], time_axis: str, step: float) -> int:
        """The number of steps until the end of the last note."""
        if time_axis not in ("ticks", "seconds"):
            raise ValueError("Not a valid axis. Axis must be 'seconds' or 'ticks'.")
        if step <= 0:
            raise ValueError("The step must be positive.")
        # a note that is shorter than a step can be in the step after its end
        last = max((max(end, start + step) for start, end in (OneHot._times(n, time_axis) for n in notes)), default=0)
        return int(np.ceil(last / step - 1e-9))

    @staticmethod
    def plot(one_hot_tensor: np.array):
        """See :func:`~musicaiz.plotters.plot_one_hot`."""
        from musicaiz.plotters import plot_one_hot

        plot_one_hot(one_hot_tensor)
