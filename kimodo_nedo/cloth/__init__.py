"""NeDO cloth tools for Blender."""

import bpy

from . import interface, jobs

def register():
    interface.register()
    bpy.app.handlers.load_pre.append(jobs.cancel_on_load)


def unregister():
    jobs.stop_active_job()
    bpy.app.handlers.load_pre.remove(jobs.cancel_on_load)
    interface.unregister()
