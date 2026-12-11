VERSION = "v6.0.0"
__version__ = VERSION

# UVR5 compared these patch strings against the online catalog to offer
# updates. Kept so the update check can tell a 6.x install from a 5.x one.
# The installer tool writes the build's tag here in its own copy (UVR6_Installer_Tool.py),
# so an installed UVR shows its build. This value is what a copy run from the source shows.
PATCH = "UVR6_Source"
