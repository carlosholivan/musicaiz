# Datasets

## Use

````python
maestro = musicaiz.load_dataset("maestro")  # downloads it the first time
for path, score in musicaiz.load_many(maestro.split("test"), func=musicaiz.load):
    ...
print(maestro.license, maestro.citation)
````

Also `lakh`, `pop909`, `aria`, `asap`, `groove`, `jsb`, `nottingham` and
[others](https://carlosholivan.github.io/musicaiz/datasets.html). Each one keeps its own license.

## How it works

### `load_dataset()`

It has no model. It is a list with the address, the license, the paper and the official splits of each dataset. The file is
downloaded from the place where its authors published it, checked, and unpacked in a folder of your computer
(`MUSICAIZ_CACHE` changes it). If the download is cut, it continues where it was. musicaiz does not copy or publish any
dataset.

MAESTRO, POP909, ASAP, Groove, JSB Chorales and Nottingham were downloaded and read without errors. Also Lakh, where 8 files of 1,500 are damaged.

## Cite

`load_dataset(name).citation` gives the paper of each dataset.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
