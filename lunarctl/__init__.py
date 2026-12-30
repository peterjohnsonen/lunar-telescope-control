"""Optimal control of a lunar telescope on a regolith foundation under moonquakes.

Python reimplementation of the M.S. thesis "Optimal Control of Lunar Structures
to Seismic Disturbances" (E. Nobre, Rutgers University, 2025).
"""

from .params import Params, corrected_params, thesis_params

__all__ = ["Params", "thesis_params", "corrected_params"]
