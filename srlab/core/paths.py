"""The project's folders. Modules take them from here, so moving a module breaks no path."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT/'web'
MODELS = ROOT/'models'              # shipped with the code
LOCAL_MODELS = ROOT/'models_local'  # installed by the user, not in git
SAMPLE = ROOT/'examples'/'nasa-astronaut.png'
