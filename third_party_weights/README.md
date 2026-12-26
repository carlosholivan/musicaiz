# Weights of other authors

These files are **not** part of the package of musicaiz and they do not have its license. musicaiz only downloads them if
you use the function that needs them.

| File | Used by | Origin | License |
|---|---|---|---|
| `basic-pitch-1.npz` | `musicaiz.transcribe()` | [Basic Pitch](https://github.com/spotify/basic-pitch) 0.4.0, Copyright 2022 Spotify AB | [Apache 2.0](https://github.com/carlosholivan/musicaiz/blob/main/third_party_weights/LICENSE-basic-pitch.txt), with this [notice](https://github.com/carlosholivan/musicaiz/blob/main/third_party_weights/NOTICE-basic-pitch.txt) |

**Changes**: only the format. `python scripts/convert_basic_pitch.py nmp.onnx basic-pitch-1.npz` takes the same numbers from
the ONNX file of the authors, and `scripts/check_transcription.py --onnx` checks that the notes are the same.

The model of the piano, [Transkun](https://github.com/Yujia-Yan/Transkun) (MIT license), is not here: musicaiz downloads it from
[Hugging Face](https://huggingface.co/TuesdayCrowd/transkun-onnx). Neither is the one of several instruments,
[YourMT3+](https://huggingface.co/mimbres/YourMT3) (Apache 2.0), which comes from [another copy in ONNX format](https://huggingface.co/ONLY4DarkKnight/YourMT3-plus-onnx).

A file is never changed once it is here. New weights get a new number, because the versions of musicaiz that are already
installed check that they download the same file.
