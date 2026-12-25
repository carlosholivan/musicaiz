import pytest
import matplotlib.pyplot as plt
import numpy as np

from musicaiz.plotters import Pianoroll, PianorollHTML, plot_one_hot
from musicaiz.plotters.pianorolls import COLOR, MAX_LABELS, _pitch_labels
from musicaiz.loaders import Musa
from musicaiz.tokenizers import OneHot


@pytest.fixture
def midi_sample(fixture_dir):
    return fixture_dir / "tokenizers" / "mmm_tokens.mid"

@pytest.fixture
def midi_multiinstr(fixture_dir):
    return fixture_dir / "midis" / "midi_changes.mid"


def test_Pianoroll_plot_instrument(midi_sample):
    # Test case: plot one instrument
    musa_obj = Musa(midi_sample)
    plot = Pianoroll(musa_obj)
    plot.plot_instruments(
        program=30,
        bar_start=0,
        bar_end=4,
        print_measure_data=True,
        show_bar_labels=False,
        show_grid=False,
        show=False,
    )
    plt.close("all")


def test_Pianoroll_plot_instruments(midi_multiinstr):
    # Test case: plot multiple instruments
    musa_obj = Musa(midi_multiinstr)
    plot = Pianoroll(musa_obj)
    plot.plot_instruments(
        program=[48, 45, 74, 49, 49, 42, 25, 48, 21, 46, 0, 15, 72, 44],
        bar_start=0,
        bar_end=4,
        print_measure_data=True,
        show_bar_labels=False,
        show_grid=True,
        show=False,
    )
    plt.close("all")


def test_PianorollHTML_plot_instrument(midi_sample):
    musa_obj = Musa(midi_sample)
    plot = PianorollHTML(musa_obj)
    plot.plot_instruments(
        program=30,
        bar_start=0,
        bar_end=2,
        show_grid=False,
        show=False,
        save_plot=False,
    )
    plt.close("all")


def test_PianorollHTML_plot_instruments(midi_multiinstr):
    musa_obj = Musa(midi_multiinstr)
    plot = PianorollHTML(musa_obj)
    plot.plot_instruments(
        program=[48, 45, 74, 49, 49, 42, 25, 48, 21, 46, 0, 15, 72, 44],
        bar_start=0,
        bar_end=4,
        show_grid=False,
        show=False,
        save_plot=False,
    )
    plt.close("all")


@pytest.mark.parametrize("unit", ["ticks", "secs"])
def test_Pianoroll_axes(midi_multiinstr, unit):
    musa = Musa(midi_multiinstr)
    plot = Pianoroll(musa, unit=unit)
    plot.plot_instruments(program=[45, 74], bar_start=0, bar_end=len(musa.bars))
    last = musa.bars[-1]
    assert plot.ax.get_xlim() == (0, last.end_ticks if unit == "ticks" else pytest.approx(last.end_sec))
    labels = [label.get_text() for label in plot.ax.get_xticklabels()]
    assert labels[:3] == ["0", "4", "8"] and len(labels) <= MAX_LABELS
    assert len(plot.ax.get_yticks()) <= MAX_LABELS
    plt.close("all")


def test_pitch_labels():
    # every pitch, in the middle of its notes
    assert _pitch_labels([60, 62]) == ([60.5, 61.5, 62.5], ["C4 (60)", "C#4 (61)", "D4 (62)"])
    assert _pitch_labels([36, 84])[1][:3] == ["C2 (36)", "E2 (40)", "G2 (43)"]
    assert _pitch_labels([0, 127])[1][:2] == ["C-1 (0)", "C0 (12)"]


@pytest.mark.parametrize("legend, unit", [("instrument", "ticks"), ("pitch", "secs")])
def test_PianorollHTML_legend(midi_multiinstr, tmp_path, legend, unit):
    musa = Musa(midi_multiinstr)
    plot = PianorollHTML(musa, unit=unit, legend=legend)
    plot.plot_instruments(
        program=[45, 48, 49, 74], bar_start=0, bar_end=6, path=tmp_path, filename="pianoroll", show=False
    )
    notes = [n for n in musa.get_notes_in_bars(0, 6) if n.instrument_prog in (45, 48, 49, 74)]
    # 6 points per note
    assert sum(len(trace.x) for trace in plot.fig.data) == 6 * len(notes)
    # one item of the legend per instrument or pitch, that hides all its notes
    shown = [trace.legendgroup for trace in plot.fig.data if trace.showlegend]
    assert len(shown) == len(set(shown)) == (4 if legend == "instrument" else len({n.pitch for n in notes}))
    assert {trace.legendgroup for trace in plot.fig.data} == set(shown)
    assert plot.fig.layout.shapes
    assert (tmp_path / "pianoroll.html").exists()


def test_more_instruments_than_colors(midi_sample):
    musa = Musa(midi_sample)
    for plot in (Pianoroll(musa), PianorollHTML(musa)):
        plot._notes_loop(musa.notes, len(COLOR) + 1)
    plt.close("all")


def test_invalid_options(midi_sample):
    for args in ({"unit": "beats"}, {"legend": "velocity"}):
        with pytest.raises(ValueError):
            PianorollHTML(Musa(midi_sample), **args)


def test_plot_one_hot(midi_sample):
    plot_one_hot(OneHot.one_hot(Musa(midi_sample).notes))
    assert np.asarray(plt.gca().images[0].get_array()).shape[0] == 128
    plt.close("all")
