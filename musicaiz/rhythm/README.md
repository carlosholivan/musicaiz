# Rhythm, and recorded performances

Time signatures, quantization, and the beats and bars of a MIDI file that somebody played.

## Use

The bars of a MIDI file that somebody played are usually wrong. `align` finds the real ones and puts each note in its
place, so the segments and the harmony work as with a score:

````python
score = musicaiz.load("recording.mid").align()
score.save("recording.musicxml")

musicaiz.load("recording.mid").detect_beats().times  # only the beats, in seconds
````

The beats come from a temporal convolutional network, as in
[Davies and Böck (2019)](https://doi.org/10.23919/EUSIPCO.2019.8902578), on the notes instead of the audio, as in
[Liu et al. (2022)](https://zenodo.org/records/7316682). See [how it works](#detect_beats-and-align).

## How it works

### `detect_beats()` and `align()`

1. **Each second is cut in 50 frames**, and each frame says which notes start, their register, pitch class, length and
   strength, and how many are sounding. The bars and the tempo of the file are ignored.
2. **The network gives the probability of a beat and of a downbeat in each frame.** Each layer looks twice as far as the one before, as in
   [Davies and Böck (2019)](https://doi.org/10.23919/EUSIPCO.2019.8902578), so it sees more than a minute at each side.
3. **Dynamic programming finds the sequence of beats**, with bars of 2, 3 or 4 beats and between 25 and 300 beats per
   minute. Changing the tempo or the metre has a cost. It is the idea of the bar pointer model of Krebs et al. (2015).
4. **`align()` divides each beat** in 1, 2, 3, 4, 6 or 8 parts. It balances how far the notes have to move and how
   simple the division is, as in [Cemgil et al. (2000)](https://doi.org/10.1162/014892600559218). Then it writes the notes in
   their place, with a change of tempo in each beat, so the piece sounds almost the same.

There are few performances with their beats that can be used commercially. So **we perform scores with a program**: in each step of
the training it takes a score, whose beats are known, and plays it with a tempo that moves, ritardandos, chords
that are not together, ornaments and different strength. The real performances of ASAP only measure the result.

## Accuracy

### Beats and downbeats

**Beats and downbeats**, F1 with a tolerance of 70 ms:

| Music | Performances | Beats | Downbeats |
|---|---|---|---|
| Classical piano (ASAP) | 431 | .625 | .429 |
| Pop piano (POP909), if the annotations from the audio and the MIDI file agree | 33 | .899 | .749 |

- **In classical piano there are many mistakes.** Models trained with other pieces of ASAP find more beats, but fewer
  downbeats: .830 and .141 [Liu et al. (2022)](https://zenodo.org/records/7316682), and .781 and .278
  [Murgul and Heizmann (2025)](https://arxiv.org/abs/2507.00466), with the numbers that the second paper gives and other test
  pieces. musicaiz was not trained with ASAP because its license does not allow the commercial use.
- **More scores are not enough.** For version 1.0 we trained it again with 4,949 more piano pieces, played at more realistic speeds, and we tried other searches. None was better in the
  pieces of the validation, so the network is still the same. The usual mistake is to find beats two or three times too fast.
- **`align()` helps, but it does not solve everything.** In 87 of those performances, the chord and the key are the ones of
  the score 53.6% of the time before `align()`, and 59.6% after it.

`python scripts/train_beats.py` measures the model again, in music that it was not trained with.

## Cite

| If you use | Please cite |
|---|---|
| `detect_beats()`, `align()` | Davies, M. E. P., & Böck, S. (2019). [Temporal convolutional networks for musical audio beat tracking](https://doi.org/10.23919/EUSIPCO.2019.8902578). *EUSIPCO*. Liu, L., Kong, Q., Morfi, V., & Benetos, E. (2022). [Performance MIDI-to-score conversion by neural beat tracking](https://zenodo.org/records/7316682). *ISMIR*, 395-402. Krebs, F., Böck, S., & Widmer, G. (2015). An efficient state-space model for joint tempo and meter tracking. *ISMIR*, 72-78. |
| `align()` | Cemgil, A. T., Desain, P., & Kappen, B. (2000). [Rhythm quantization for transcription](https://doi.org/10.1162/014892600559218). *Computer Music Journal*, 24(2), 60-76. |
| The songs used to train `melody()` and `detect_beats()` | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*, 38-45. And Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://doi.org/10.17613/1my2-dm23). *Music Encoding Conference Proceedings 2021*, 131-136. |
| The performances that measure `detect_beats()` | Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). [ASAP: A dataset of aligned scores and performances for piano transcription](https://zenodo.org/records/4245490). *ISMIR*, 534-541. |

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
