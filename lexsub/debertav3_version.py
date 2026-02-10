import torch
import os

torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
print("Torch lib dir:", torch_lib)
print("libnvrtc files:", [f for f in os.listdir(torch_lib) if "nvrtc" in f])
