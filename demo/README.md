---
title: musicaiz
emoji: 🎼
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: agpl-3.0
short_description: Analyze scores, MIDI files and recordings
tags:
  - music
  - midi
  - musicxml
  - music-transcription
  - music-analysis
---

# Demo of musicaiz

[musicaiz](https://github.com/carlosholivan/musicaiz) is a Python library to analyze, compare and prepare symbolic music. This demo has its functions
in a web page, for scores (MIDI, MusicXML and ABC) and for recordings (WAV, MP3, M4A, FLAC and OGG) and videos (MP4, MOV, WEBM, MKV and AVI):

- the key, the Roman numerals and the cadences
- sections, phrases and motifs, and the parts of a fugue
- voices, melody and difficulty
- the notes of a recording, with three models: any instrument, piano, or several instruments
- the score and the pianoroll, with the analysis on them, to look at them or download them
- the tokens of 8 tokenizers
- up to 20 metrics to compare generated music with real music

The analyses make mistakes: [how good it is](https://github.com/carlosholivan/musicaiz#how-good-it-is).

## In your computer

````
git clone https://github.com/carlosholivan/musicaiz
cd musicaiz/demo
pip install -r requirements.txt gradio==6.34.0
python app.py
````

Videos and M4A files also need [ffmpeg](https://ffmpeg.org).

## License

The demo and musicaiz have the [AGPL v3 license](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md). The models of the recordings and the harmony
for non-commercial use are not here: they are downloaded when somebody uses them, with
[their own licenses](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/audio/README.md#license-of-the-models). The minuet of the examples is by Christian Petzold, and
the fugue was written for this demo.
