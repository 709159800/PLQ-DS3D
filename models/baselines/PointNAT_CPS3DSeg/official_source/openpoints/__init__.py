"""Minimal PointNAT runtime package.

The untouched upstream repository is copied into ``official_source``.  The
OPT-SND adapter imports only the model and CUDA operators, so importing the
package must not eagerly import optional dataset/visualisation dependencies.
"""
