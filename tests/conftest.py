import sys
from pathlib import Path

# Make `import mp245` work without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # for `import app.main`
