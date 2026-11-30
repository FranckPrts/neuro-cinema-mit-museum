"""Moved to `neurocinema.room` (the engine uses it too). Kept so the viewer and
the camera bench can still `import room_geometry`."""

from neurocinema.room import *  # noqa: F403
from neurocinema.config import ConfigError  # noqa: F401
from neurocinema.room import (DEFAULTS, WALL_NAMES, RoomError, configured_room_file, gaze_dir,  # noqa: F401
                             hit, load_room, walls)
