import os
import torch
import uuid
from PIL import Image
from diffusers import StableDiffusionPipeline
from datetime import datetime
from .gpu_watchdog import check_gpu_memory_for_sd


class StableDiffusion21Generator:
    def __init__(self, model_path="/workspace/Wonder3D/models/sd21_v2-1_768-ema-pruned.safetensors", device="cuda"):
        """
        Initialize the Stable Diffusion 2.1 pipeline
        
        Args:
            model_path (str): Path to the local SD 2.1 model file
            device (str): Device to run inference on ("cuda" or "cpu")
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        self.pipeline = None
        self.images_dir = "images"
        
        # Create images directory if it doesn't exist
        os.makedirs(self.images_dir, exist_ok=True)
        
    def load_pipeline(self):
        """Load the Stable Diffusion pipeline"""
        if self.pipeline is None:
            print("Loading Stable Diffusion 2.1 pipeline...")
            
            # Check if model file exists
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.pipeline = StableDiffusionPipeline.from_single_file(
                self.model_path,
                torch_dtype=torch.float32,  # Using fp32 for stability
                safety_checker=None,
                requires_safety_checker=False
            )
            
            # Enable memory efficient attention if available
            if hasattr(self.pipeline.unet, 'enable_xformers_memory_efficient_attention'):
                try:
                    self.pipeline.unet.enable_xformers_memory_efficient_attention()
                    print("Enabled xformers memory efficient attention")
                except Exception as e:
                    print(f"Could not enable xformers: {e}")
            
            self.pipeline = self.pipeline.to(self.device)
            print(f"Pipeline loaded on {self.device}")
    
    def generate_image(self, 
                      prompt, 
                      negative_prompt="blurry, low quality, distorted, deformed",
                      width=768, 
                      height=768, 
                      num_inference_steps=50, 
                      guidance_scale=7.5, 
                      seed=None,
                      save_image=True):
        """
        Generate an image from a text prompt
        
        Args:
            prompt (str): Text prompt for image generation
            negative_prompt (str): Negative prompt to avoid unwanted features
            width (int): Image width (default: 768 for SD 2.1)
            height (int): Image height (default: 768 for SD 2.1)
            num_inference_steps (int): Number of denoising steps
            guidance_scale (float): Classifier-free guidance scale
            seed (int): Random seed for reproducibility
            save_image (bool): Whether to save the image to disk
            
        Returns:
            tuple: (PIL.Image, str) - Generated image and file path (if saved)
        """
        # Check GPU memory before proceeding
        is_safe, memory_message = check_gpu_memory_for_sd()
        if not is_safe:
            raise RuntimeError(f"Cannot generate image: {memory_message}")
        
        # Ensure pipeline is loaded
        self.load_pipeline()
        
        # Set up generator for reproducibility
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Generate image
        print(f"Generating image with prompt: '{prompt[:50]}...'")
        with torch.no_grad():
            result = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="pil"
            )
        
        image = result.images[0]
        
        # Save image if requested
        file_path = None
        if save_image:
            file_path = self._save_image(image, prompt)
            print(f"Image saved to: {file_path}")
        
        return image, file_path
    
    def _save_image(self, image, prompt):
        """
        Save image to disk with timestamp and unique ID
        
        Args:
            image (PIL.Image): Image to save
            prompt (str): Original prompt (for filename)
            
        Returns:
            str: File path where image was saved
        """
        # Create filename with timestamp and unique ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        
        # Clean prompt for filename (remove special characters)
        clean_prompt = "".join(c for c in prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        clean_prompt = clean_prompt.replace(' ', '_')[:50]  # Limit length
        
        filename = f"sd21_{timestamp}_{unique_id}_{clean_prompt}.png"
        file_path = os.path.join(self.images_dir, filename)
        
        # Save image
        image.save(file_path, "PNG")
        return file_path
    
    def clear_cache(self):
        """Clear GPU cache to free memory"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Global instance for reuse
_sd_generator = None

def get_sd21_generator():
    """Get or create global SD 2.1 generator instance"""
    global _sd_generator
    if _sd_generator is None:
        _sd_generator = StableDiffusion21Generator()
    return _sd_generator


def generate_sd21_image(prompt, 
                       negative_prompt="blurry, low quality, distorted, deformed",
                       width=768,  # SD 2.1 default resolution
                       height=768, 
                       steps=50, 
                       guidance_scale=7.5, 
                       seed=42):
    """
    Convenient function for Gradio integration
    
    Args:
        prompt (str): Text prompt
        negative_prompt (str): Negative prompt
        width (int): Image width (default: 768 for SD 2.1)
        height (int): Image height (default: 768 for SD 2.1)
        steps (int): Number of inference steps
        guidance_scale (float): CFG scale
        seed (int): Random seed
        
    Returns:
        PIL.Image: Generated image
    """
    try:
        generator = get_sd21_generator()
        image, file_path = generator.generate_image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            save_image=True
        )
        return image
    except Exception as e:
        print(f"Error generating image: {e}")
        # Return a blank image in case of error
        return Image.new('RGB', (width, height), color='gray')


if __name__ == "__main__":
    # Test the generator
    generator = StableDiffusion21Generator()
    
    test_prompt = "a beautiful landscape with mountains and a lake, photorealistic, high quality"
    image, file_path = generator.generate_image(test_prompt, seed=42)
    
    print(f"Test image generated and saved to: {file_path}")
    image.show()  # Display the image
