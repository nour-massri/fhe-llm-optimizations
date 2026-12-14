"""Synchronized same-process snapshots; post-compute weight eviction is diagnostic."""
import ctypes
import json
import os
from pathlib import Path
import time

CURRENT_STAGE=0
def set_stage(first):
    global CURRENT_STAGE
    CURRENT_STAGE=first

C = ctypes.CDLL('libcudart.so')
N = ctypes.CDLL('libnvidia-ml.so.1')
N.nvmlInit_v2.restype = ctypes.c_int
assert N.nvmlInit_v2() == 0
handle = ctypes.c_void_p()
assert N.nvmlDeviceGetHandleByUUID(os.environ['CERIUM_GPU_UUID'].encode(), ctypes.byref(handle)) == 0
class Memory(ctypes.Structure):
    _fields_ = [('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]

def snapshot(label):
    assert C.cudaDeviceSynchronize() == 0
    free,total=ctypes.c_size_t(),ctypes.c_size_t()
    assert C.cudaMemGetInfo(ctypes.byref(free),ctypes.byref(total)) == 0
    mem=Memory(); assert N.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(mem)) == 0
    graphs={}
    for i,name in enumerate(['used_current','used_high','reserved_current','reserved_high']):
        value=ctypes.c_ulonglong();status=C.cudaDeviceGetGraphMemAttribute(0,i,ctypes.byref(value))
        graphs[name]={'status':status,'bytes':value.value}
    import torch
    row={'first_block':CURRENT_STAGE,'label':label,'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns(),
         'cuda_free':free.value,'cuda_total':total.value,'cuda_used':total.value-free.value,
         'nvml_used':mem.used,'nvml_free':mem.free,'nvml_total':mem.total,
         'graph_memory':graphs,'torch_allocated':torch.cuda.memory_allocated(),
         'torch_reserved':torch.cuda.memory_reserved(),
         'host_status':{k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines()) if k in ('VmRSS','VmHWM','VmLck')}}
    if path := os.environ.get('CERIUM_MEMORY_PROBES'):
        with open(path, 'a') as handle:
            handle.write(json.dumps(row) + '\n')
    print('MEMORY_PROBE '+json.dumps(row),flush=True)
    return row

class MemLocation(ctypes.Structure):
    _fields_=[('type',ctypes.c_int),('id',ctypes.c_int)]

def force_weight_eviction():
    # The native read-mostly advice can retain a GPU replica after host prefetch.
    # Collapse those replicas, then migrate each still-live encoded-weight range.
    live={}
    with open(os.environ['CERIUM_ALLOCATION_LEDGER']) as f:
        for line in f:
            ns,api,ptr,size,status,*_=line.split('\t',5)
            if int(status):continue
            if api=='cudaMallocManaged':live[ptr]=int(size)
            elif api=='cudaFree':live.pop(ptr,None)
    assert len(live)==24 and sum(live.values())==118145155072,live
    C.cudaMemAdvise.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,MemLocation]
    C.cudaMemPrefetchAsync.argtypes=[ctypes.c_void_p,ctypes.c_size_t,MemLocation,ctypes.c_uint,ctypes.c_void_p]
    kinds=['attention_matmul_qkv','attention_matmul_o','rmsnorm_att','rmsnorm_ffn','ffn_matmul_vw','ffn_matmul_o']
    snapshot('before_forced_weight_eviction')
    for i,(ptr,size) in enumerate(live.items()):
        address=ctypes.c_void_p(int(ptr,16))
        assert C.cudaMemAdvise(address,size,2,MemLocation(2,0))==0
        assert C.cudaMemPrefetchAsync(address,size,MemLocation(2,0),0,None)==0
        snapshot(f'forced_offload:{kinds[i//4]}:block{i%4}:bytes{size}')
    snapshot('forced_all_weights_offloaded')
