import os

import numpy as np
from setuptools import Extension, setup

# Adding OpenCV to project
# ************************

# Adding sources of the project
# *****************************

SOURCES = ["../cpp_utils/cloud/cloud.cpp",
             "neighbors/neighbors.cpp",
             "wrapper.cpp"]

compile_args = ["/std:c++14"] if os.name == "nt" else [
    "-std=c++11",
    "-D_GLIBCXX_USE_CXX11_ABI=0",
]

module = Extension(name="radius_neighbors",
                    sources=SOURCES,
                    extra_compile_args=compile_args)


setup(ext_modules=[module], include_dirs=[np.get_include()])







