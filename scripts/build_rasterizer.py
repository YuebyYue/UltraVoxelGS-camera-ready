"""Build the bundled ultrasound CUDA rasterizer in place."""
import os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'third_party/diff-gaussian-rasterization-ultra'
if not (root/'third_party/glm/glm/glm.hpp').is_file():
    raise FileNotFoundError('Missing bundled GLM headers')
subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=root,
               env=dict(os.environ,MAX_JOBS=os.environ.get('MAX_JOBS','4')),check=True)
