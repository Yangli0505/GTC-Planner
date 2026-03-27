import torch
import pytorch_lightning as pl
import os

print("=== 环境诊断 ===")
print(f"PL version: {pl.__version__}")
print(f"Torch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"CUDNN version: {torch.backends.cudnn.version()}")
print(f"Deterministic: {torch.backends.cudnn.deterministic}")
print(f"PL_DISABLE_FORK: {os.environ.get('PL_DISABLE_FORK')}")
print(f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")