import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ""
os.environ["PYTORCH_DETERMINISTIC"] = "0"
import torch
torch.use_deterministic_algorithms(False)
print("Deterministic algorithms enabled:", torch.are_deterministic_algorithms_enabled())