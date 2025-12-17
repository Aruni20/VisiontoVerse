"""Vision module for image captioning (Image → Text)."""
import os
import google.generativeai as genai
from PIL import Image
from typing import Optional


def caption_image(image: Image.Image, api_key: str = None) -> str:
    """
    Generate a textual caption/description from an uploaded image.
    
    Args:
        image: PIL Image object
        api_key: Gemini API key (if None, reads from GEMINI_API_KEY env var)
        
    Returns:
        Textual description of the image
        
    Raises:
        ValueError: If API key is not found
        Exception: If API call fails
    """
    if api_key is None:
        api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable not set. "
            "Please set it or pass api_key parameter."
        )
    
    try:
        genai.configure(api_key=api_key)
        
        # Try vision-capable models (gemini-2.5 models support vision)
        model_names = [
            'gemini-2.5-flash',        # Fastest, supports vision
            'gemini-2.5-pro',          # More capable, supports vision
            'gemini-2.0-flash',        # Alternative
            'gemini-flash-latest',     # Latest flash
            'gemini-pro-latest',       # Latest pro
        ]
        
        last_error = None
        for model_name in model_names:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content([
                    "Describe this image in detail, focusing on: "
                    "1. Characters and their appearance (if any mythological/epic figures are visible), "
                    "2. Scene setting and context, "
                    "3. Actions or events depicted, "
                    "4. Any symbols, objects, or elements that might relate to Indian epics or mythology. "
                    "Provide a comprehensive description that could be used to identify the scene or story.",
                    image
                ])
                return response.text
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                # If it's a 404 or not found, try next model
                if '404' in str(e) or 'not found' in error_str or 'not supported' in error_str:
                    continue
                # For other errors, raise immediately
                raise Exception(f"Error calling Gemini Vision API with model {model_name}: {e}")
        
        # If all models failed, raise the last error
        raise Exception(f"Error calling Gemini Vision API: All models failed. Last error: {last_error}")
    except Exception as e:
        raise Exception(f"Error processing image: {e}")

