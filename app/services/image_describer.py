from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import openai
import base64
import io
from PIL import Image
import os
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize OpenAI client
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise ValueError("OPENAI_API_KEY environment variable is required")

client = openai.OpenAI(api_key=openai.api_key)


# Configuration
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
MAX_IMAGE_DIMENSION = 2000  # Resize if larger

def validate_image(file: UploadFile) -> None:
    """Validate uploaded image file"""
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Check file extension
    file_extension = file.filename.lower().split('.')[-1] if '.' in file.filename else ''
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"File extension '{file_extension}' not allowed. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

def resize_image(image: Image.Image, max_dimension: int = MAX_IMAGE_DIMENSION) -> Image.Image:
    """Resize image if it's too large while maintaining aspect ratio"""
    width, height = image.size
    
    if width <= max_dimension and height <= max_dimension:
        return image
    
    # Calculate new dimensions
    if width > height:
        new_width = max_dimension
        new_height = int(height * (max_dimension / width))
    else:
        new_height = max_dimension
        new_width = int(width * (max_dimension / height))
    
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string"""
    buffer = io.BytesIO()
    
    # Convert RGBA to RGB if necessary
    if image.mode == 'RGBA':
        background = Image.new('RGB', image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[-1])
        image = background
    
    image.save(buffer, format='JPEG', quality=85, optimize=True)
    buffer.seek(0)
    
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def get_detailed_description_prompt(custom_prompt: Optional[str] = None) -> str:
    """Get the prompt for image description"""
    if custom_prompt:
        return custom_prompt
    
    return """Describe this image in comprehensive detail for search and indexing purposes. Include:

1. **Main subjects and objects**: What are the primary elements in the image?
2. **Visual composition**: Colors, lighting, perspective, framing, depth
3. **Setting and environment**: Location type, indoor/outdoor, time of day, weather
4. **Style and technique**: Photography style, artistic elements, filters, mood
5. **Text and signage**: Any visible text, signs, or written elements
6. **People and activities**: If present, describe actions, expressions, clothing
7. **Atmosphere and mood**: The overall feeling or emotion conveyed
8. **Technical aspects**: Image quality, focus, exposure, any notable camera techniques

Provide a natural, flowing description that captures both obvious and subtle details. This description will be used for semantic search, so include varied terminology and synonyms that users might search for."""

async def call_chatgpt_vision(image_base64: str, prompt: str) -> str:
    """Call ChatGPT Vision API to get image description"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # Use gpt-4o-mini for vision capabilities
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}",
                                "detail": "high"  # Use "high" for detailed analysis
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
            temperature=0.3,  # Lower temperature for more consistent descriptions
        )
        
        return response.choices[0].message.content.strip()
    
    except openai.RateLimitError:
        logger.error("OpenAI API rate limit exceeded")
        raise HTTPException(status_code=429, detail="API rate limit exceeded. Please try again later.")
    
    except openai.AuthenticationError:
        logger.error("OpenAI API authentication failed")
        raise HTTPException(status_code=500, detail="API authentication error")
    
    except Exception as e:
        logger.error(f"OpenAI API error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate description: {str(e)}")
