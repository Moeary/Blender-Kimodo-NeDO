# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender extension for Kimodo motion synthesis and NeDO cloth simulation."""
from . import services, motion, cloth

__version__ = "1.0.0"


def register():
    services.register()
    motion.register()
    cloth.register()


def unregister():
    cloth.unregister()
    motion.unregister()
    services.unregister()
