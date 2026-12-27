# Citing

## Papers

If you use musicaiz in your research, please cite the library **and the papers of the methods you use**.

The library:

````bibtex
@article{HernandezOlivan2023musicaiz,
    title = {Musicaiz: A python library for symbolic music generation, analysis and visualization},
    author = {Carlos Hernandez-Olivan and Jose R. Beltran},
    journal = {SoftwareX},
    volume = {22},
    pages = {101365},
    year = {2023},
    doi = {10.1016/j.softx.2023.101365}
}
````

The sections, phrases and motifs of `segment()`. The default model uses the novelty of this paper as one of its signals:

````bibtex
@article{HernandezOlivan2026structure,
    title = {Symbolic music structure analysis with graph representations and changepoint detection methods},
    author = {Carlos Hernandez-Olivan and Jose R. Beltran},
    journal = {Neurocomputing},
    volume = {666},
    pages = {132208},
    year = {2026},
    doi = {10.1016/j.neucom.2025.132208}
}
````

musicaiz implements or builds on the work of these authors:

| If you use | Please cite |
|---|---|
| `segment()`, default model | Foote, J. (2000). Automatic audio segmentation using a measure of audio novelty. *IEEE ICME*, 1, 452-455. Serrà, J., Müller, M., Grosche, P., & Arcos, J. L. (2014). [Unsupervised music structure annotation by time series structure features and segment similarity](https://petergrosche.github.io/publication/serra-2014-unsupervised). *IEEE Transactions on Multimedia*, 16(5), 1229-1240. Our signals of texture and repetition are inspired by them. |
| `segment("gpelt")` | Killick, R., Fearnhead, P., & Eckley, I. A. (2012). [Optimal detection of changepoints with a linear computational cost](https://arxiv.org/abs/1101.1438). *Journal of the American Statistical Association*, 107(500), 1590-1598. |
| `segment()`, `musa_to_graph` | Jeong, D., Kwon, T., Kim, Y., & Nam, J. (2019). [Graph neural network for music score data and modeling expressive piano performance](https://proceedings.mlr.press/v97/jeong19a.html). *ICML*, 3060-3070. |
| `harmony()` | Micchi, G., Gotham, M., & Giraud, M. (2020). [Not all roads lead to Rome: Pitch representation and model architecture for automatic harmonic analysis](https://doi.org/10.5334/tismir.45). *Transactions of the ISMIR*, 3(1), 42-54. And Nápoles López, N., Gotham, M., & Fujinaga, I. (2021). [AugmentedNet: A Roman numeral analysis network with synthetic training examples and additional tonal tasks](https://zenodo.org/records/5624533). *ISMIR*, 404-411. Our network is smaller and different, but it takes the tasks from them. |
| The analyses used to train `harmony()` | Gotham, M., Micchi, G., Nápoles López, N., & Sailor, M. (2023). [When in Rome: A meta-corpus of functional harmony](https://doi.org/10.5334/tismir.165). *Transactions of the ISMIR*, 6. Devaney, J., Arthur, C., Condit-Schultz, N., & Nisula, K. (2015). [Theme and variation encodings with Roman numerals (TAVERN)](https://ir.webis.de/anthology/2015.ismir_conference-2015.101/): A new data set for symbolic music analysis. *ISMIR*, 728-734. And BPS-FH, below. |
| `harmony("noncommercial")` | The papers of `harmony()`, and Neuwirth, M., Harasim, D., Moss, F. C., & Rohrmeier, M. (2018). [The Annotated Beethoven Corpus (ABC): A dataset of harmonic analyses of all Beethoven string quartets](https://doi.org/10.3389/fdigh.2018.00016). *Frontiers in Digital Humanities*, 5, 16. And Hentschel et al. (2025), below, for the Distant Listening Corpus. |
| `harmony("rules")` | Raphael, C., & Stoddard, J. (2004). [Functional harmonic analysis using probabilistic models](https://muse.jhu.edu/article/172092). *Computer Music Journal*, 28(3), 45-52. And Uehara, Y. (2024). [Unsupervised learning of harmonic analysis based on neural HSMM with code quality templates](https://arxiv.org/abs/2403.04135). *arXiv:2403.04135*. Our algorithm takes ideas from both, it does not reproduce them. |
| `voices()` | Karystinaios, E., Foscarin, F., & Widmer, G. (2023). [Musical voice separation as link prediction: Modeling a musical perception task as a multi-trajectory tracking problem](https://arxiv.org/abs/2304.14848). *IJCAI*, 3866-3874. Chew, E., & Wu, X. (2004). Separating voices in polyphonic music: A contig mapping approach. *CMMR*, 1-20. And McLeod, A., & Steedman, M. (2016). [HMM-based voice separation of MIDI performance](https://doi.org/10.1080/09298215.2015.1136650). *Journal of New Music Research*, 45(1), 17-26. |
| `fugue()` | Giraud, M., Groult, R., Leguy, E., & Levé, F. (2015). [Computational fugue analysis](https://doi.org/10.1162/COMJ_a_00300). *Computer Music Journal*, 39(2), 77-96. Also for the analysis that measures it. |
| `motifs()` | Meredith, D., Lemström, K., & Wiggins, G. A. (2002). [Algorithms for discovering repeated patterns in multidimensional representations of polyphonic music](https://doi.org/10.1076/jnmr.31.4.321.14162). *Journal of New Music Research*, 31(4), 321-345. |
| The motifs that measure `motifs()` | Hsiao, Y. W., Hung, T. Y., Chen, T. P., & Su, L. (2023). [BPS-Motif: A dataset for repeated pattern discovery of polyphonic symbolic music](https://archives.ismir.net/ismir2023/paper/000032.pdf). *ISMIR*, 281-288. |
| `difficulty()` | Ramoneda, P., Eremenko, V., D'Hooge, A., Parada-Cabaleiro, E., & Serra, X. (2024). [Towards explainable and interpretable musical difficulty estimation: A parameter-efficient approach](https://arxiv.org/abs/2408.00473). *arXiv:2408.00473*. |
| `spell()` | Meredith, D. (2006). [The ps13 pitch spelling algorithm](https://research.gold.ac.uk/id/eprint/1007). *Journal of New Music Research*, 35(2), 121-159. |
| `tension()` | Herremans, D., & Chew, E. (2016). [Tension ribbons: Quantifying and visualising tonal tension](https://www.dorienherremans.com/sites/default/files/paper_tenor_dh_preprint_small.pdf). *TENOR*. And Chew, E. (2000). *Towards a mathematical model of tonality*. PhD thesis, MIT, for the spiral array. |
| `load_match()`, `expression()` | Foscarin, F., Karystinaios, E., Peter, S. D., Cancino-Chacón, C., Grachten, M., & Widmer, G. (2022). [The match file format: Encoding alignments between scores and performances](https://arxiv.org/abs/2206.01104). *Music Encoding Conference*. The parameters of the performance are the ones of the library Partitura, below. |
| The scores that train `difficulty()` | Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). [PDMX: A large-scale public domain MusicXML dataset for symbolic music processing](https://arxiv.org/abs/2409.10831). *ICASSP*. |
| `melody()` | Simonetta, F., Cancino-Chacón, C., Ntalampiras, S., & Widmer, G. (2019). [A convolutional approach to melody line identification in symbolic scores](https://arxiv.org/abs/1906.10547). *ISMIR*, 924-931. |
| `detect_beats()`, `align()` | Davies, M. E. P., & Böck, S. (2019). [Temporal convolutional networks for musical audio beat tracking](https://doi.org/10.23919/EUSIPCO.2019.8902578). *EUSIPCO*. Liu, L., Kong, Q., Morfi, V., & Benetos, E. (2022). [Performance MIDI-to-score conversion by neural beat tracking](https://zenodo.org/records/7316682). *ISMIR*, 395-402. Krebs, F., Böck, S., & Widmer, G. (2015). An efficient state-space model for joint tempo and meter tracking. *ISMIR*, 72-78. |
| `transcribe()` | Bittner, R. M., Bosch, J. J., Rubinstein, D., Meseguer-Brocal, G., & Ewert, S. (2022). [A lightweight instrument-agnostic model for polyphonic note transcription and multipitch estimation](https://arxiv.org/abs/2203.09893). *ICASSP*. The network and its weights are theirs. |
| `transcribe(model="piano")` | Yan, Y., & Duan, Z. (2024). [Scoring time intervals using non-hierarchical transformer for automatic piano transcription](https://arxiv.org/abs/2404.09466). *ISMIR*. And Yan, Y., Cwitkowitz, F., & Duan, Z. (2021). [Skipping the frame-level: Event-based piano transcription with neural semi-CRFs](https://openreview.net/forum?id=DGA8XbJ8FVd). *NeurIPS*. The network and its weights are theirs. |
| `transcribe(model="multi")` | Chang, S., Benetos, E., Kirchhoff, H., & Dixon, S. (2024). [YourMT3+: Multi-instrument music transcription with enhanced transformer architectures and cross-dataset stem augmentation](https://arxiv.org/abs/2407.04822). *MLSP*. The network and its weights are theirs. |
| The recordings that measure `transcribe()` | Hawthorne, C., et al. (2019). [Enabling factorized piano music modeling and generation with the MAESTRO dataset](https://openreview.net/forum?id=r1lYRjC9F7). *ICLR*. Li, B., Liu, X., Dinesh, K., Duan, Z., & Sharma, G. (2019). [Creating a multitrack classical music performance dataset for multimodal music analysis](https://doi.org/10.1109/TMM.2018.2856090). *IEEE Transactions on Multimedia*, 21(2), 522-535. Manilow, E., Wichern, G., Seetharaman, P., & Le Roux, J. (2019). [Cutting music source separation some Slakh: A dataset to study the impact of training data quality and quantity](https://arxiv.org/abs/1909.08494). *WASPAA*. And ASAP, below. |
| `align()` | Cemgil, A. T., Desain, P., & Kappen, B. (2000). [Rhythm quantization for transcription](https://doi.org/10.1162/014892600559218). *Computer Music Journal*, 24(2), 60-76. |
| The songs used to train `melody()` and `detect_beats()` | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*, 38-45. And Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://doi.org/10.17613/1my2-dm23). *Music Encoding Conference Proceedings 2021*, 131-136. |
| The performances that measure `detect_beats()` | Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). [ASAP: A dataset of aligned scores and performances for piano transcription](https://zenodo.org/records/4245490). *ISMIR*, 534-541. |
| The comparison with AnalysisGNN | Karystinaios, E., Hentschel, J., Neuwirth, M., & Widmer, G. (2025). [AnalysisGNN: A unified music analysis model with graph neural networks](https://arxiv.org/abs/2509.06654). *CMMR*. And Hentschel, J., Rammos, Y., Neuwirth, M., & Rohrmeier, M. (2025). [A corpus and a modular infrastructure for the empirical study of (an)notated music](https://doi.org/10.1038/s41597-025-04976-z). *Scientific Data*, 12, 685. |
| `key()`, method `k-k` (default) | Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review*, 89(4), 334-368. |
| `key()`, method `temperley` | Temperley, D. (1999). What's key for key? The Krumhansl-Schmuckler key-finding algorithm reconsidered. *Music Perception*, 17(1), 65-100. |
| `key()`, method `a-s` | Albrecht, J., & Shanahan, D. (2013). The use of large corpora to train a new type of key-finding algorithm: An improved treatment of the minor mode. *Music Perception*, 31(1), 59-67. |
| `tokenize("remi")` | Huang, Y. S., & Yang, Y. H. (2020). Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. *ACM Multimedia*, 1180-1188. With several instruments, also Zeng, M., et al. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630), and for REMI+, von Rütte, D., Biggio, L., Kilcher, Y., & Hofmann, T. (2023). [FIGARO: Controllable music generation using learned and expert features](https://arxiv.org/abs/2201.10936). *ICLR*. |
| `tokenize("mmm")` | Ens, J., & Pasquier, P. (2020). [MMM: Exploring conditional multi-track music generation with the transformer](https://arxiv.org/abs/2008.06048). *arXiv:2008.06048*. |
| `tokenize("cpword")` | Hsiao, W. Y., Liu, J. Y., Yeh, Y. C., & Yang, Y. H. (2021). [Compound word transformer: Learning to compose full-song music over dynamic directed hypergraphs](https://arxiv.org/abs/2101.02402). *AAAI*, 35(1), 178-186. |
| `tokenize("octuple")` | Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630). *Findings of ACL-IJCNLP*. |
| `tokenize("music_transformer")` | Huang, C. Z. A., et al. (2019). [Music Transformer: Generating music with long-term structure](https://arxiv.org/abs/1809.04281). *ICLR*. And Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020). [This time with feeling: Learning expressive musical performance](https://arxiv.org/abs/1808.03715). *Neural Computing and Applications*, 32(4), 955-967. |
| `tokenize("anticipation")` | Thickstun, J., Hall, D., Donahue, C., & Liang, P. (2024). [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620). *Transactions on Machine Learning Research*. |
| `tokenize("beat")` | Qian, L., et al. (2026). [BEAT: Tokenizing and generating symbolic music by uniform temporal steps](https://arxiv.org/abs/2604.19532). *ICML*. |
| `tokenize("agogic")` | Chen, J., et al. (2026). [Agogic: Performance-timed music tokens for LLM-native text-to-symbolic-music generation](https://arxiv.org/abs/2608.03999). *arXiv:2608.03999*. |
| `train_tokenizer()` | Fradet, N., Gutowski, N., Chhel, F., & Briot, J.-P. (2023). [Byte pair encoding for symbolic music](https://arxiv.org/abs/2301.11975). *EMNLP*, and the paper of the tokenizer that you train. |
| `evaluate`, metrics of each piece | Wu, S. L., & Yang, Y. H. (2020). [The Jazz Transformer on the front line: Exploring the shortcomings of AI-composed music through quantitative measures](https://arxiv.org/abs/2008.01307). *ISMIR* (entropies and groove similarity). And Dong, H. W., Chen, K., McAuley, J., & Berg-Kirkpatrick, T. (2020). [MusPy: A toolkit for symbolic music generation](https://arxiv.org/abs/2008.01951). *ISMIR* (polyphony and scale consistency). |
| `evaluate`, `eval` | Yang, L. C., & Lerch, A. (2020). [On the evaluation of generative models in music](https://doi.org/10.1007/s00521-018-3849-7). *Neural Computing and Applications*, 32(9), 4773-4784. |
| `compute_ssm(ssm_type="louie")` | Louie, W. [MusicPlot: Interactive self-similarity matrix for music structure visualization](https://wlouie1.github.io/MusicPlot/musicplot_paper.pdf). |
| Rhythm features | Roig, C., Tardón, L. J., Barbancho, I., & Barbancho, A. M. (2014). [Automatic melody composition based on a probabilistic model of music style and harmonic rules](https://doi.org/10.1016/j.knosys.2014.08.018). *Knowledge-Based Systems*, 71, 419-434. |
| `get_syncopations`, `syncopation_per_bar` | Longuet-Higgins, H. C., & Lee, C. S. (1984). [The rhythmic interpretation of monophonic music](https://online.ucpress.edu/mp/article-abstract/1/4/424/46430). *Music Perception*, 1(4), 424-441. |
| The songs that train the phrases of `segment()` | Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). [PDMX: A large-scale public domain MusicXML dataset for symbolic music processing](https://arxiv.org/abs/2409.10831). *ICASSP*. |
| The chorales used to train `segment()` | Cuthbert, M. S., & Ariza, C. (2010). [music21: A toolkit for computer-aided musicology and symbolic music data](https://dspace.mit.edu/handle/1721.1/84963). *ISMIR*. |
| The BPS-FH dataset | Chen, T. P., & Su, L. (2018). [Functional harmony recognition of symbolic music data with multi-task recurrent neural networks](https://ismir2018.ismir.net/doc/pdfs/178_Paper.pdf). *ISMIR*, 90-97. |

The accuracy, the validation and the comparison of this page also use these datasets and libraries. Cite them if you use them or their numbers:

| Work | Paper |
|---|---|
| Lakh MIDI Dataset | Raffel, C. (2016). [Learning-based methods for comparing sequences, with applications to audio-to-MIDI alignment and matching](http://colinraffel.com/publications/thesis.pdf). PhD thesis, Columbia University. |
| MAESTRO | Hawthorne, C., et al. (2019). [Enabling factorized piano music modeling and generation with the MAESTRO dataset](https://arxiv.org/abs/1810.12247). *ICLR*. |
| Groove MIDI Dataset | Gillick, J., Roberts, A., Engel, J., Eck, D., & Bamman, D. (2019). [Learning to groove with inverse sequence transformations](https://arxiv.org/abs/1905.06118). *ICML*. |
| POP909 | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*. |
| Phrases of POP909 | Dai, S., Zhang, H., & Dannenberg, R. B. (2020). [Automatic analysis and influence of hierarchical structure on melody, rhythm and harmony in popular music](https://arxiv.org/abs/2010.07518). |
| ASAP | Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). [ASAP: A dataset of aligned scores and performances for piano transcription](https://github.com/fosfrancesco/asap-dataset). *ISMIR*. |
| Essen folk songs | Schaffrath, H. (1995). [The Essen folksong collection in the Humdrum kern format](https://github.com/ccarh/essen-folksong-collection). Edited by D. Huron. CCARH. |
| OpenScore, songs | Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://github.com/OpenScore/Lieder). *Music Encoding Conference*. |
| OpenScore, quartets | Gotham, M. R. H., Redbond, M., Bower, B., & Jonas, P. (2023). [The OpenScore String Quartet corpus](https://github.com/OpenScore/StringQuartets). *DLfM*. |
| Partitura | Cancino-Chacón, C., et al. (2022). [Partitura: A Python package for symbolic music processing](https://arxiv.org/abs/2206.01071). *Music Encoding Conference*. |
| symusic | Liao, Y., Luo, Z., et al. (2024). [symusic: A swift and unified toolkit for symbolic music processing](https://github.com/Yikai-Liao/symusic). *ISMIR late-breaking demo*. |
| MidiTok | Fradet, N., et al. (2021). [MidiTok: A Python package for MIDI file tokenization](https://arxiv.org/abs/2310.17202). *ISMIR late-breaking demo*. |

`load_dataset(name).citation` gives the paper of each dataset. If you use other ones, cite the papers listed in [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/__init__.py).
