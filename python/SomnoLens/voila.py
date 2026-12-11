"""Settings file of the Voila server when `voila` is launched from this folder (SomnoLens/): the same settings as
tools/voila.py, which says why they exist. Not a module. Launch with `voila`, not with `python -m voila`, which would run
this file instead of the Voila package."""
load_subconfig('tools/voila.py')    # noqa: F821 (Voila gives this function to the settings file it reads)
