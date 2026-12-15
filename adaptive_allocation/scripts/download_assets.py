"""Download the model and GSM8K into the project folder (same revisions we used)."""
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]

snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                  local_dir=ROOT / "Qwen2.5-1.5B-Instruct")
snapshot_download("openai/gsm8k", repo_type="dataset", revision="740312add88f781978c0658806c59bc2815b9866",
                  local_dir=ROOT / "gsm8k", allow_patterns=["main/*"])
print("done")
