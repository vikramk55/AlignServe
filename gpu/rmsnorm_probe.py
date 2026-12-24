"""Optional CUDA kernel and Flash SDPA test; requires NVIDIA CUDA toolkit.
Not used in CPU results. Run only in an appropriate developer environment.
"""

import torch
from torch.utils.cpp_extension import load_inline

CPP = """
#include <torch/extension.h>
torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps);
"""
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void rmsnorm(const float* x,const float* w,float* y,int n,float eps) {
  __shared__ float accum[256];
  int row=blockIdx.x, t=threadIdx.x;
  float ss=0.0f;
  for(int i=t;i<n;i+=blockDim.x) { float v=x[row*n+i]; ss+=v*v; }
  accum[t]=ss; __syncthreads();
  for(int s=128;s>0;s>>=1) {
    if(t<s) accum[t]+=accum[t+s];
    __syncthreads();
  }
  float inv=rsqrtf(accum[0]/n+eps);
  for(int i=t;i<n;i+=blockDim.x) y[row*n+i]=x[row*n+i]*inv*w[i];
}
torch::Tensor rmsnorm_cuda(torch::Tensor x,torch::Tensor w,double eps) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device()==w.device(),"CUDA tensors on same device");
  TORCH_CHECK(x.scalar_type()==torch::kFloat32 && w.scalar_type()==torch::kFloat32,"float32 only");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),"contiguous only");
  TORCH_CHECK(x.dim()==2 && w.dim()==1 && x.size(1)==w.size(0) && x.numel()>0,"invalid dimensions");
  c10::cuda::CUDAGuard guard(x.device());
  auto y=torch::empty_like(x);
  rmsnorm<<<x.size(0),256,0,at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(),w.data_ptr<float>(),y.data_ptr<float>(),x.size(1),(float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
"""


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: no GPU evidence produced.")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    ext = load_inline(
        name="alignserve_rmsnorm",
        cpp_sources=CPP,
        cuda_sources=CUDA,
        functions=["rmsnorm_cuda"],
        with_cuda=True,
        verbose=True,
    )
    x = torch.randn(128, 768, device="cuda")
    w = torch.randn(768, device="cuda")
    ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w
    torch.testing.assert_close(ext.rmsnorm_cuda(x, w, 1e-5), ref, rtol=1e-5, atol=1e-6)

    def bench(fn):
        for _ in range(10):
            fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 100

    print("RMSNorm fused ms:", bench(lambda: ext.rmsnorm_cuda(x, w, 1e-5)))
    print(
        "PyTorch expression ms:",
        bench(lambda: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w),
    )
    q = torch.randn(2, 8, 128, 64, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    def attention(backend):
        with sdpa_kernel(backend):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    math = attention(SDPBackend.MATH)
    flash = attention(SDPBackend.FLASH_ATTENTION)
    torch.testing.assert_close(math, flash, rtol=0.02, atol=0.02)
    print("Flash ms:", bench(lambda: attention(SDPBackend.FLASH_ATTENTION)))
    print("Math ms:", bench(lambda: attention(SDPBackend.MATH)))


if __name__ == "__main__":
    main()
