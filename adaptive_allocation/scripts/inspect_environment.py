"""Save python / torch / GPU versions to results/environment.json."""
import json, subprocess, sys, platform
from pathlib import Path
out = {"python": sys.version, "platform": platform.platform()}
try:
    import torch, transformers, numpy
    out.update(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
               numpy=numpy.__version__, cuda_available=torch.cuda.is_available())
except Exception as e:
    out["import_error"] = repr(e)
out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines()
import os; out["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RESULTS  # noqa: E402
p = RESULTS / "environment.json"
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
