import torch
import subprocess
from typing import Optional, Tuple
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GPUMemoryChecker:
    def __init__(self, min_free_memory_gb: float = 4.0):
        """
        GPU Memory Checker for pre-execution checks
        
        Args:
            min_free_memory_gb (float): Minimum free VRAM required in GB
        """
        self.min_free_memory_gb = min_free_memory_gb
        
        # Check if CUDA is available
        self.cuda_available = torch.cuda.is_available()
        if not self.cuda_available:
            logger.warning("CUDA not available, GPU monitoring disabled")
            
    def get_gpu_memory_info(self):
        """
        Get current GPU memory information
        
        Returns:
            dict: Memory info with total, allocated, cached, free memory in bytes
        """
        if not self.cuda_available:
            return None
            
        try:
            # Get memory info from PyTorch
            allocated = torch.cuda.memory_allocated()
            cached = torch.cuda.memory_reserved()
            total = torch.cuda.get_device_properties(0).total_memory
            free = total - allocated
            
            memory_info = {
                'total_gb': total / 1024**3,
                'allocated_gb': allocated / 1024**3,
                'cached_gb': cached / 1024**3,
                'free_gb': free / 1024**3,
                'total_bytes': total,
                'allocated_bytes': allocated,
                'cached_bytes': cached,
                'free_bytes': free
            }
            
            # Also try to get info from nvidia-smi for more accurate system-wide usage
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    if lines:
                        total_mb, used_mb, free_mb = map(int, lines[0].split(', '))
                        memory_info.update({
                            'nvidia_total_gb': total_mb / 1024,
                            'nvidia_used_gb': used_mb / 1024,
                            'nvidia_free_gb': free_mb / 1024,
                            'nvidia_total_bytes': total_mb * 1024**2,
                            'nvidia_used_bytes': used_mb * 1024**2,
                            'nvidia_free_bytes': free_mb * 1024**2
                        })
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                pass  # nvidia-smi not available or failed
                
            return memory_info
            
        except Exception as e:
            logger.error(f"Error getting GPU memory info: {e}")
            return None
    
    def check_memory_safety(self) -> Tuple[bool, str]:
        """
        Check if it's safe to run memory-intensive operations
        
        Returns:
            tuple: (is_safe, message)
        """
        if not self.cuda_available:
            return True, "CUDA not available"
        
        memory_info = self.get_gpu_memory_info()
        if memory_info is None:
            return False, "Could not get GPU memory information"
        
        # Use nvidia-smi info if available, otherwise use PyTorch info
        free_gb = memory_info.get('nvidia_free_gb', memory_info['free_gb'])
        used_gb = memory_info.get('nvidia_used_gb', memory_info['allocated_gb'])
        total_gb = memory_info.get('nvidia_total_gb', memory_info['total_gb'])
        
        is_safe = free_gb >= self.min_free_memory_gb
        
        if is_safe:
            message = f"GPU Memory OK: {free_gb:.1f}GB free / {total_gb:.1f}GB total"
        else:
            message = (f"⚠️ LOW GPU MEMORY: Only {free_gb:.1f}GB free (need {self.min_free_memory_gb}GB). "
                      f"Used: {used_gb:.1f}GB / {total_gb:.1f}GB total. "
                      f"Please close VRAM-intensive tasks first!")
        
        return is_safe, message
    
    def force_cleanup(self):
        """Force cleanup GPU memory cache"""
        if self.cuda_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            logger.info("GPU cache cleared")
    
    def get_memory_status(self) -> dict:
        """Get current memory status as dict"""
        is_safe, message = self.check_memory_safety()
        memory_info = self.get_gpu_memory_info()
        return {
            'is_safe': is_safe,
            'message': message,
            'memory_info': memory_info,
            'min_required_gb': self.min_free_memory_gb,
            'cuda_available': self.cuda_available
        }


# Global instance
_gpu_checker = None

def get_gpu_checker(min_free_memory_gb: float = 4.0) -> GPUMemoryChecker:
    """Get or create global GPU memory checker instance"""
    global _gpu_checker
    if _gpu_checker is None:
        _gpu_checker = GPUMemoryChecker(min_free_memory_gb=min_free_memory_gb)
    return _gpu_checker


def check_gpu_memory_for_sd() -> Tuple[bool, str]:
    """
    Convenience function to check if GPU memory is safe for Stable Diffusion
    
    Returns:
        tuple: (is_safe, message)
    """
    checker = get_gpu_checker()
    return checker.check_memory_safety()


def require_gpu_memory(min_gb: float = 4.0):
    """
    Decorator to ensure sufficient GPU memory before running a function
    
    Args:
        min_gb (float): Minimum required free memory in GB
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            checker = get_gpu_checker(min_gb)
            is_safe, message = checker.check_memory_safety()
            
            if not is_safe:
                raise RuntimeError(f"Insufficient GPU memory: {message}")
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


if __name__ == "__main__":
    # Example usage
    checker = GPUMemoryChecker(min_free_memory_gb=4.0)
    
    # Check current status
    status = checker.get_memory_status()
    print(f"Memory status: {status['message']}")
    
    # Test the convenience function
    is_safe, message = check_gpu_memory_for_sd()
    print(f"Safe for SD: {is_safe} - {message}")
    
    # Test cleanup
    if checker.cuda_available:
        print("Cleaning up GPU cache...")
        checker.force_cleanup()
        
        # Check again after cleanup
        is_safe, message = check_gpu_memory_for_sd()
        print(f"After cleanup: {is_safe} - {message}")
