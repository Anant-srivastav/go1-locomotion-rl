"""Upload the trained policy + model card to your Hugging Face account.
First run `hf auth login` yourself (paste your own write token).
Usage: python3 scripts/upload_to_hf.py <hf-username> [--student]
(system python3: it has huggingface_hub + safetensors; the project .venv does not)"""
import os
import sys
import tempfile

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

user = sys.argv[1]
repo = f"{user}/go1-locomotion-teacher-student"
root = os.path.join(os.path.dirname(__file__), "..")
files = {"teacher.safetensors": "runs/teacher/teacher_final.pt"}
if "--student" in sys.argv:
    files["student.safetensors"] = "runs/student/student_final.pt"

api = HfApi()
api.create_repo(repo, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    for name, ckpt in files.items():
        net = torch.load(os.path.join(root, ckpt), map_location="cpu", weights_only=False)["net"]
        save_file({k: v.contiguous() for k, v in net.items()}, os.path.join(tmp, name))  # weights only, no optimizer
    api.upload_folder(folder_path=tmp, repo_id=repo, commit_message="Upload policy weights")
gif = os.path.join(root, "results", "demo.gif")  # made by scripts/render_demo.py
if os.path.exists(gif):
    api.upload_file(path_or_fileobj=gif, path_in_repo="demo.gif", repo_id=repo)
api.upload_file(path_or_fileobj=os.path.join(root, "hf", "README.md"), path_in_repo="README.md", repo_id=repo)
print(f"https://huggingface.co/{repo}")
