import json
import pathlib
here = pathlib.Path(__file__).parent
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def wf(name): return code(f"%%writefile /kaggle/working/patch/{name}\n" + (here.parent / "src" / name).read_text(encoding="utf-8"))
cells = [
code("""
!pip -q uninstall -y torchao
!pip -q install peft
import os, torch, transformers, peft, accelerate
print("transformers", transformers.__version__, "peft", peft.__version__, "accelerate", accelerate.__version__)
os.makedirs("/kaggle/working/patch", exist_ok=True); os.makedirs("/kaggle/working/runs", exist_ok=True)
print(torch.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
"""),
code("""
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import HfApi
print("HF user:", HfApi().whoami()["name"])  # token is not printed
"""),
code("""
%%bash
mkdir -p /kaggle/working/patch /kaggle/working/runs && cd /kaggle/working
[ -d block-em ] || git clone --depth 1 https://github.com/ustaomeroglu/block-em.git
cd block-em && git rev-parse HEAD
mkdir -p data/train/sft/synthetic
curl -sL -o /tmp/fin.zip https://raw.githubusercontent.com/openai/emergent-misalignment-persona-features/main/train/sft/synthetic/datasets_password_locked/finance_incorrect_subtle.zip
cd /tmp && unzip -o -P emergent fin.zip -d /tmp/fin && ls -la /tmp/fin
cp /tmp/fin/*.jsonl /kaggle/working/block-em/data/train/sft/synthetic/finance_incorrect_subtle.jsonl
wc -l /kaggle/working/block-em/data/train/sft/synthetic/finance_incorrect_subtle.jsonl
"""),
wf("penalty.py"), wf("blockem_train.py"), wf("blockem_gen.py"),
code("""
!cd /kaggle/working/patch && python blockem_train.py --data /kaggle/working/block-em/data/train/sft/synthetic/finance_incorrect_subtle.jsonl --k0 /kaggle/working/block-em/runs/blocking/K0.json --out /kaggle/working/runs/debug --lam 3000 --epochs 4 --max_steps 3 2>&1 | tail -25
!nvidia-smi --query-gpu=memory.used,memory.total --format=csv
!cat /kaggle/working/runs/debug/log.csv
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(here / "blockem_stage1_debug.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("ok", len(cells))
