import ctypes, os, torch
lib = ctypes.CDLL(os.path.abspath("build/mhc_ext/probe_ext.so"))
lib.probe_launch.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
t = torch.zeros(1, device="cuda")
lib.probe_launch(t.data_ptr(), 41.0, torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
print("probe result", float(t.item()))
