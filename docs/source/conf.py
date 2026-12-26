"""Configuration of the documentation. Build it with ``make -C docs html``."""

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

import musicaiz  # noqa: E402

# -- Project -----------------------------------------------------------------

project = "musicaiz"
author = "Carlos Hernandez-Olivan"
copyright = f"2022, {author}"
version = release = musicaiz.__version__
language = "en"

# -- Extensions --------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",  # the examples of the guides are run with: make -C docs doctest
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "numpydoc",
    "myst_parser",  # accuracy and citing come from the README of each module, and some pages have formulas
    "sphinx_copybutton",
    "sphinx_design",
]
myst_enable_extensions = ["dollarmath"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_mock_imports = ["prettytable", "torch", "tqdm"]  # PyTorch is too big for this
numpydoc_show_class_members = False

copybutton_exclude = ".linenos, .gp, .go"  # neither >>> nor the output are copied

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# The examples run in an empty directory that only has the files of _static/examples
doctest_global_setup = f"""
import os, shutil, tempfile
_directory = tempfile.mkdtemp()
shutil.copytree({os.path.abspath("_static/examples")!r}, _directory, dirs_exist_ok=True)
os.chdir(_directory)
import musicaiz
score = musicaiz.load("minuet_in_g.musicxml")
"""
doctest_test_doctest_blocks = ""  # only the blocks marked as doctest

# -- HTML --------------------------------------------------------------------

html_theme = "furo"
html_title = f"musicaiz {release}"
html_logo = "_static/logo.png"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_theme_options = {
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#5b3fc4",
        "color-brand-content": "#5b3fc4",
    },
    "dark_css_variables": {
        "color-brand-primary": "#b3a1ff",
        "color-brand-content": "#b3a1ff",
    },
    "source_repository": "https://github.com/carlosholivan/musicaiz",
    "source_branch": "main",
    "source_directory": "docs/source/",
}
html_sidebars = {
    "**": [
        "sidebar/brand.html", "sidebar/search.html", "sidebar/scroll-start.html",
        "sidebar/navigation.html", "sidebar/scroll-end.html",
    ]
}
