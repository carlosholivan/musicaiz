"""The extension in C. Everything else is in pyproject.toml."""

import platform
import sys
import sysconfig

from setuptools import Extension, setup

# one binary for every version of Python, except for the ones without the stable API
STABLE = platform.python_implementation() == "CPython" and not sysconfig.get_config_var("Py_GIL_DISABLED")

setup(
    ext_modules=[
        Extension(
            "musicaiz._fast",
            ["musicaiz/_fast.c"],
            # the seconds must be the same as the ones of numpy in every processor
            extra_compile_args=[] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"],
            define_macros=[("Py_LIMITED_API", "0x03090000")] if STABLE else [],
            py_limited_api=STABLE,
            optional=True,  # without a compiler, musicaiz works with the versions in Python
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp39"}} if STABLE else {},
)
