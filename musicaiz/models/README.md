# Models

A small GPT in PyTorch that learns to write tokens of music, as an example to start your own. It has no trained weights. Install it with
`pip install "musicaiz[models]"`.

| File | What it does |
|---|---|
| [configs.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/transformer_composers/configs.py) | the sizes of the model and of the training |
| [dataset.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/transformer_composers/dataset.py) | the sequences of tokens |
| [train.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/transformer_composers/train.py) | trains it |
| [generate.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/transformer_composers/generate.py) | writes new sequences |

To know if your model writes music like the real one, use [`musicaiz.evaluate`](https://carlosholivan.github.io/musicaiz/guide/evaluate.html). Which tokens the recent models
use is in [Recent models](https://carlosholivan.github.io/musicaiz/recent_models.html).

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
