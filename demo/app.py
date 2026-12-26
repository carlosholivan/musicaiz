"""The demo of musicaiz, for a Space of Hugging Face. ``python app.py`` runs it in your computer."""

from __future__ import annotations

import functools
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path

try:
    import spaces  # only for ZeroGPU, the free computers of Hugging Face. It has to be before the rest
except ImportError:
    spaces = None

import gradio as gr

import analysis as mz

HERE = Path(__file__).parent
FILES = Path(tempfile.gettempdir()) / "musicaiz-demo"
KEEP = 3600  # seconds
REPOSITORY = "https://github.com/carlosholivan/musicaiz"
logger = logging.getLogger("musicaiz.demo")

MODELS = [
    ("Any instrument with pitch (Basic Pitch), a few seconds", "basic-pitch"),
    ("Piano alone (Transkun), two minutes or more", "piano"),
    ("Several instruments, drums and voice (YourMT3+), two minutes or more", "multi"),
]
HARMONY = [
    ("Network of the package", "learned"),
    ("Rules, without a network", "rules"),
    ("Network with weights for non-commercial use (CC BY-NC-SA 4.0)", "noncommercial"),
]

INTRO = f"""
# musicaiz
Give it a score, a MIDI file, a recording or a video, and it finds its key, chords, form, motifs, voices, melody and difficulty.
It is a free library of Python: `pip install musicaiz`. [Code]({REPOSITORY}) · [Documentation](https://carlosholivan.github.io/musicaiz/) ·
[How good it is]({REPOSITORY}#how-good-it-is)
"""

ABOUT = f"""
### What to expect
The analyses are predictions, and they make mistakes. [How good it is]({REPOSITORY}#how-good-it-is) says how many, measured in music that
the models had not seen. The difficulty was only checked with the piano, and the melody with songs.

### Limits of this demo
Scores of {mz.MAX_SCORE_BYTES // 1_000_000} MB and {mz.MAX_NOTES:,} notes, the first {mz.MAX_SECONDS} seconds of a recording or a video, and {mz.MAX_FILES} files in each set
to evaluate. The library has none of them.

### Your files
They are sent to the server of this Space to analyze them, and deleted after an hour or two. Nobody trains anything with them.
In your own computer, musicaiz does not send anything.

### Licenses
- **musicaiz** and this demo: [AGPL v3]({REPOSITORY}/blob/main/LICENSE.md). The code of the demo is in the *Files* tab of the Space and in
  [the repository]({REPOSITORY}/tree/main/demo).
- **Models of the recordings**. They are of other authors and are downloaded when somebody uses them: Basic Pitch (Apache 2.0, Spotify),
  Transkun (MIT, Yujia Yan) and YourMT3+ (Apache 2.0, Sungkyun Chang and others). They learned from MAESTRO and other datasets that do not allow
  commercial use, so [read this]({REPOSITORY}/blob/main/musicaiz/audio/README.md#license-of-the-models) before you put them in a product.
- **Harmony for non-commercial use**: its weights are [CC BY-NC-SA 4.0]({REPOSITORY}/blob/main/noncommercial_weights/README.md). They are only downloaded
  if you choose them, and they are not in the package.
- **Example of the evaluation**: tunes of the [Nottingham Music Database](https://github.com/jukedeck/nottingham-dataset) (GPL-3.0), downloaded when it is used.
- **Examples**: a minuet by Christian Petzold, and a fugue written for this demo.

### Cite
If you use the results, please cite musicaiz **and the papers of the methods that you use**: they are in [CITING.md]({REPOSITORY}/blob/main/CITING.md).
"""


if spaces is not None:
    @spaces.GPU(duration=1)
    def _not_used():
        """ZeroGPU does not start without a function like this one. musicaiz never needs a GPU, so nobody spends their quota."""


def _folder() -> Path:
    """A new folder for the files of a result."""
    FILES.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(dir=FILES))


def _delete_old_files():
    """Gradio only deletes its copies."""
    while True:
        time.sleep(600)
        for folder in FILES.glob("*"):
            try:
                if time.time() - folder.stat().st_mtime > KEEP:
                    shutil.rmtree(folder, ignore_errors=True)
            except FileNotFoundError:
                pass


def _shown(function):
    """The person sees the reason of an error that they can solve. The rest go to the log."""
    @functools.wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except gr.Error:
            raise
        except mz.DemoError as error:
            raise gr.Error(str(error), duration=15) from error
        except Exception as error:
            logger.exception("Unexpected error")
            raise gr.Error("Something failed with this piece. Try with another one, or open an issue with the file.") from error
    return run


def _needs(piece):
    if piece is None:
        raise mz.DemoError("Analyze a piece first.")
    return piece


def _analyze(piece: mz.Piece, progress: gr.Progress):
    """Everything that is shown, in the order of OUTPUTS."""
    folder = _folder()
    progress(0.5, "Finding the form and the harmony")
    last = min(len(piece.musa.bars), 24)
    score = mz.draw_score(piece, 1, last)
    roll = mz.draw_pianoroll(piece)
    chords, cadences = mz.harmony_tables(piece)
    progress(0.7, "Finding the voices, the melody and the motifs")
    motif_image, motif_table, motif_text = mz.motifs(piece, folder)
    fugue_image, fugue_table, fugue_text = mz.fugue(piece, folder)
    causes, levels = mz.difficulty_table(piece)
    progress(0.9, "Writing the files")
    return (
        piece, mz.summary(piece), mz.sound(piece), mz.write_files(piece, folder),
        score, 1, last, roll, "learned", chords, cadences, mz.segments_table(piece),
        gr.Image(motif_image, visible=motif_image is not None), motif_text, motif_table,
        gr.Image(fugue_image, visible=fugue_image is not None), fugue_text, fugue_table,
        mz.draw_voices(piece), mz.draw_melody(piece), levels, causes, "remi", *tokens(piece, "remi"),
        gr.Column(visible=True),
    )


@_shown
def analyze_score(file, progress=gr.Progress()):
    if not file:
        raise mz.DemoError("Choose a file, or one of the examples.")
    progress(0.1, "Reading the file")
    return _analyze(mz.read_piece(file), progress)


@_shown
def analyze_recording(file, model, progress=gr.Progress()):
    if not file:
        raise mz.DemoError("Choose a file, or record yourself.")
    progress(0.1, "Listening to the recording")
    return _analyze(mz.read_recording(file, model), progress)


@_shown
def draw(piece, first, last, segments, harmony):
    return mz.draw_score(_needs(piece), first or 1, last or 1, segments, harmony)


@_shown
def harmony(piece, method):
    return mz.harmony_tables(_needs(piece), method)


@_shown
def tokens(piece, tokenizer):
    text = mz.tokenize(_needs(piece), tokenizer)
    file = _folder() / f"{tokenizer}.txt"
    file.write_text(text, encoding="utf-8")
    start = text[:3000]
    return start + (" ..." if len(text) > len(start) else ""), f"{len(text.split()):,} tokens", str(file)


@_shown
def evaluate(generated, reference, groups):
    return mz.evaluate(generated or [], reference or [], groups)


@_shown
def evaluate_example(groups):
    generated, reference = mz.example_sets(_folder())
    return (generated, reference, *mz.evaluate(generated, reference, groups, "random pitches"))


OCCURRENCES = ["Theme", "Form", "Bar", "Voice", "Semitones", "Likeness"]

with gr.Blocks(title="musicaiz", delete_cache=(KEEP, KEEP)) as demo:
    state = gr.State(time_to_live=KEEP)
    gr.Markdown(INTRO)
    with gr.Tab("Analyze"):
        with gr.Tabs():
            with gr.Tab("Score or MIDI"):
                score_file = gr.File(label=f"A file: {', '.join(mz.SCORES)}", file_types=mz.SCORES, height=150)
                score_button = gr.Button("Analyze", variant="primary")
            with gr.Tab("Recording"):
                recording = gr.Audio(label="WAV, MP3, M4A, FLAC or OGG", type="filepath", sources=["upload", "microphone"])
                model = gr.Radio(MODELS, value="basic-pitch", label="What is playing?")
                recording_button = gr.Button("Transcribe and analyze", variant="primary")
            with gr.Tab("Video"):
                video = gr.File(label="Your own video: MP4, MOV, WEBM, MKV or AVI", file_types=["video"], height=150)
                video_model = gr.Radio(MODELS, value="basic-pitch", label="What is playing?")
                video_button = gr.Button("Transcribe and analyze", variant="primary")
        with gr.Row():
            score_examples = [
                ("Example: minuet, MusicXML", "minuet_in_g.musicxml"), ("Example: short fugue, ABC", "short_fugue.abc"),
                ("Example: played minuet, MIDI", "minuet_performance.mid"),
            ]
            example_buttons = [(gr.Button(name, size="sm"), str(HERE / "examples" / file)) for name, file in score_examples]
            recording_example = gr.Button("Example: recording of a piano, OGG", size="sm")
        with gr.Column(visible=False) as results:
            with gr.Row():
                summary = gr.Markdown()
                with gr.Column():
                    sound = gr.Audio(label="How it sounds, with a simple synthesizer", interactive=False)
                    files = gr.File(label="With the analysis in MusicXML, and in MIDI", file_count="multiple", interactive=False)
            with gr.Tab("Score"):
                with gr.Row(equal_height=True):
                    first = gr.Number(1, label="First bar", precision=0, minimum=1)
                    last = gr.Number(24, label=f"Last bar, {mz.MAX_BARS} at once", precision=0, minimum=1)
                    with_segments = gr.Checkbox(True, label="Sections, phrases and motifs")
                    with_harmony = gr.Checkbox(True, label="Harmony")
                    draw_button = gr.Button("Draw")
                score_view = gr.HTML()
            with gr.Tab("Pianoroll"):
                roll_view = gr.HTML()
            with gr.Tab("Harmony"):
                method = gr.Dropdown(HARMONY, value="learned", label="Model")
                chords = gr.Dataframe(headers=["Bar", "Time", "Key", "Chord", "Quality"], label="Chords", interactive=False)
                cadences = gr.Dataframe(headers=["Bar", "Time", "Cadence", "Key", "Chords"], label="Cadences", interactive=False)
            with gr.Tab("Form"):
                segments = gr.Dataframe(headers=["Segment", "First bar", "Last bar", "Start", "End"], interactive=False)
            with gr.Tab("Motifs"):
                motif_text = gr.Markdown()
                motif_image = gr.Image(show_label=False, interactive=False)
                motif_table = gr.Dataframe(headers=OCCURRENCES, interactive=False)
            with gr.Tab("Fugue"):
                fugue_text = gr.Markdown()
                fugue_image = gr.Image(show_label=False, interactive=False)
                fugue_table = gr.Dataframe(headers=OCCURRENCES, interactive=False)
            with gr.Tab("Voices"):
                voices_view = gr.HTML()
            with gr.Tab("Melody"):
                melody_view = gr.HTML()
            with gr.Tab("Difficulty"):
                levels = gr.Markdown()
                causes = gr.Dataframe(headers=["Part", "Cause", "Points"], interactive=False)
            with gr.Tab("Tokens"):
                tokenizer = gr.Dropdown(mz.TOKENIZERS, value="remi", label="Tokenizer")
                token_count = gr.Markdown()
                token_text = gr.Textbox(label="The first ones", lines=12, max_lines=12, interactive=False)
                token_file = gr.File(label="All of them", interactive=False)
    with gr.Tab("Evaluate generated music"):
        gr.Markdown(
            "Compare the music of your model with real music, with up to 20 metrics. They say if two sets are alike, **not if the music is good**. "
            "OA goes from 0 to 1, and 1 is the most alike. *OA of real music* is what a part of the reference gets against the rest: "
            f"the best that you can expect. [The metrics]({REPOSITORY}/blob/main/docs/source/metrics.md)"
        )
        with gr.Row():
            generated = gr.File(label="Generated, at least 4 files", file_count="multiple", file_types=mz.SCORES, height=200)
            reference = gr.File(label="Real music, at least 4 files", file_count="multiple", file_types=mz.SCORES, height=200)
        groups = gr.CheckboxGroup(
            [("Pitch, rhythm and copied notes", "core"), ("Harmony, slower", "harmony"), ("Repetition of motifs, slower", "structure")],
            value=["core"], label="Metrics",
        )
        with gr.Row():
            evaluate_button = gr.Button("Evaluate", variant="primary")
            evaluate_example_button = gr.Button("Example: folk tunes against others with random pitches")
        report_text = gr.Markdown()
        report = gr.Dataframe(
            headers=["Metric", "Group", "Generated", "Reference", "OA", "OA, 95 %", "OA of real music", "KLD"], interactive=False,
        )
        latex = gr.Code(label="The table for a paper, in LaTeX", language="latex")
    with gr.Tab("About"):
        gr.Markdown(ABOUT)

    OUTPUTS = [
        state, summary, sound, files, score_view, first, last, roll_view, method, chords, cadences, segments,
        motif_image, motif_text, motif_table, fugue_image, fugue_text, fugue_table, voices_view, melody_view, levels, causes,
        tokenizer, token_text, token_count, token_file, results,
    ]
    score_button.click(analyze_score, score_file, OUTPUTS, api_name="analyze_score")
    recording_button.click(analyze_recording, [recording, model], OUTPUTS, api_name="analyze_recording")
    # the same function, so its API is also the same
    video_button.click(analyze_recording, [video, video_model], OUTPUTS, api_visibility="private")
    for button, path in example_buttons:
        button.click(lambda path=path: path, None, score_file, api_visibility="private").then(
            analyze_score, score_file, OUTPUTS, api_visibility="private")
    recording_example.click(
        lambda: (str(HERE / "examples" / "minuet_recording.ogg"), "piano"), None, [recording, model], api_visibility="private",
    ).then(analyze_recording, [recording, model], OUTPUTS, api_visibility="private")
    draw_button.click(draw, [state, first, last, with_segments, with_harmony], score_view, api_visibility="private")
    # .input and not .change, because an analysis also writes these values
    method.input(harmony, [state, method], [chords, cadences], api_visibility="private")
    tokenizer.input(tokens, [state, tokenizer], [token_text, token_count, token_file], api_visibility="private")
    evaluate_button.click(evaluate, [generated, reference, groups], [report, report_text, latex], api_name="evaluate")
    evaluate_example_button.click(
        evaluate_example, groups, [generated, reference, report, report_text, latex], api_visibility="private")

# the computer has two processors, and the models of the recordings use all of them
demo.queue(default_concurrency_limit=2, max_size=30)

if __name__ == "__main__":
    threading.Thread(target=_delete_old_files, daemon=True).start()
    demo.launch(max_file_size="200mb", run_history=False, theme=gr.themes.Soft())
