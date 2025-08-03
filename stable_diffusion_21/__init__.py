"""
Stable Diffusion 2.1 module for Wonder3D
"""

from .sd21 import StableDiffusion21Generator, generate_sd21_image, get_sd21_generator
from .gpu_watchdog import check_gpu_memory_for_sd, GPUMemoryChecker, require_gpu_memory

__all__ = [
    'StableDiffusion21Generator',
    'generate_sd21_image', 
    'get_sd21_generator',
    'check_gpu_memory_for_sd',
    'GPUMemoryChecker',
    'require_gpu_memory'
]
