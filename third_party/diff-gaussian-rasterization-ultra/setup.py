#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
A_MIN_DEFINE = os.environ.get("DIFF_GAUSS_A_MIN", "1e-4f")
ATTEN_EXP_SCALE_DEFINE = os.environ.get("DIFF_GAUSS_ATTEN_EXP_SCALE", "2.0f")
ATTEN_DZ_DEFINE = os.environ.get("DIFF_GAUSS_ATTEN_DZ", "(1.0f / 320.0f)")
NVCC_ARGS = [
    "-I" + os.path.join(ROOT, "third_party/glm/"),
    f"-DGS_A_MIN={A_MIN_DEFINE}",
    f"-DGS_ATTEN_EXP_SCALE={ATTEN_EXP_SCALE_DEFINE}",
    f"-DGS_ATTEN_DZ={ATTEN_DZ_DEFINE}",
]

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            extra_compile_args={"nvcc": NVCC_ARGS})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
