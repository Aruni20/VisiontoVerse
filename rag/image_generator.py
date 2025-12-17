"""Image generation module (Text → Image)."""
import os
from typing import Optional, List
from PIL import Image
import io
import requests
import urllib.parse

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


def generate_image_from_prompt(
    prompt: str,
    api_key: str = None,
    method: str = "pollinations"
) -> Optional[Image.Image]:
    """
    Generate an image from a text prompt.
    
    Args:
        prompt: Text description for image generation
        api_key: Not used (kept for compatibility)
        method: Generation method - "pollinations" (default) or "prompt_only"
        
    Returns:
        PIL Image object, or None if generation fails or method is "prompt_only"
        
    Raises:
        Exception: If generation fails
    """
    if method == "pollinations":
        return _generate_with_pollinations(prompt)
    elif method == "prompt_only":
        return None  # Just return the prompt, no generation
    else:
        raise ValueError(f"Unknown method: {method}. Use 'pollinations' or 'prompt_only'")


def _generate_with_pollinations(prompt: str) -> Optional[Image.Image]:
    """
    Generate image using Pollinations AI (free, no API key needed).
    Optimized for comic-style storytelling images.
    
    Args:
        prompt: Text description for image generation (should include comic style instructions)
        
    Returns:
        PIL Image object
    """
    try:
        # Clean and enhance prompt for comic-style storytelling
        clean_prompt = prompt.strip()
        
        # Ensure comic book style is emphasized
        if "comic" not in clean_prompt.lower() and "story" in clean_prompt.lower():
            clean_prompt = f"comic book illustration, {clean_prompt}"
        
        # Build URL with parameters optimized for storytelling/comic style
        base_url = "https://image.pollinations.ai/prompt"
        
        # URL encode the prompt
        encoded_prompt = urllib.parse.quote(clean_prompt)
        
        # Parameters optimized for comic/storytelling style
        params = {
            "width": 1024,
            "height": 1024,
            "model": "flux",  # Good for detailed illustrations
            "enhance": True,
            "private": False,
            "nologo": True
        }
        
        # Build full URL
        url = f"{base_url}/{encoded_prompt}"
        param_string = "&".join([f"{k}={v}" for k, v in params.items() if v is not None])
        if param_string:
            url += f"?{param_string}"
        
        # Request the image with longer timeout for detailed images
        response = requests.get(url, timeout=90, stream=True)
        
        if response.status_code == 200:
            # Read image data
            image_bytes = response.content
            image = Image.open(io.BytesIO(image_bytes))
            return image
        else:
            raise Exception(f"Pollinations API returned status {response.status_code}: {response.text[:200]}")
            
    except requests.exceptions.Timeout:
        raise Exception("Pollinations API timeout. Please try again.")
    except requests.exceptions.RequestException as e:
        raise Exception(f"Error connecting to Pollinations API: {e}")
    except Exception as e:
        raise Exception(f"Error generating image with Pollinations: {e}")


def generate_image_from_rag_prompt(
    base_prompt: str,
    retrieved_verses: list,
    api_key: str = None,
    method: str = "pollinations"
) -> Optional[Image.Image]:
    """
    Generate image from RAG-retrieved context.
    
    Args:
        base_prompt: Base image prompt
        retrieved_verses: List of (KBEntry, similarity_score) tuples
        api_key: Not used (kept for compatibility)
        method: Generation method
        
    Returns:
        PIL Image object
    """
    # Enhance prompt with verse context
    enhanced_prompt = base_prompt
    if retrieved_verses:
        verse_context = " ".join([
            entry.image_prompt_en 
            for entry, _ in retrieved_verses[:3]  # Use top 3
        ])
        enhanced_prompt = f"{base_prompt}. Additional context: {verse_context}"
    
    return generate_image_from_prompt(enhanced_prompt, api_key, method)


def generate_sequential_images(descriptions: List[str], method: str = "pollinations") -> List[Image.Image]:
    """
    Generate multiple images from a list of descriptions.
    
    Args:
        descriptions: List of image description strings
        method: Generation method
        
    Returns:
        List of PIL Image objects
    """
    images = []
    for i, desc in enumerate(descriptions, 1):
        try:
            image = generate_image_from_prompt(desc, method=method)
            if image:
                images.append(image)
        except Exception as e:
            # Continue with other images even if one fails
            print(f"Warning: Failed to generate image {i}: {e}")
            continue
    return images

