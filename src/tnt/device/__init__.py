"""Device resolution and runtime policy: seeding, determinism, precision."""

from tnt.device._resolve import resolve_device as resolve_device
from tnt.device._runtime import autocast as autocast
from tnt.device._runtime import configure_determinism as configure_determinism
from tnt.device._runtime import seed_everything as seed_everything
from tnt.device._runtime import synchronize as synchronize
