from fastapi import APIRouter, File, UploadFile, HTTPException
from typing import Optional
import io
from PIL import Image
import logging
from app.models.image_models import ImageDescriptionResponse
from app.services.image_describer import (
    validate_image,
    resize_image,
    image_to_base64,
    get_detailed_description_prompt,
    call_chatgpt_vision,
    MAX_FILE_SIZE
)

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter()

@router.post("/describe-image", response_model=ImageDescriptionResponse)
async def describe_image_endpoint(file: UploadFile = File(...), custom_prompt: Optional[str] = None):
    """
    Upload an image and get a detailed AI-generated description
    """
    try:
        # Validate file size
        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413, 
                detail=f"File size exceeds {MAX_FILE_SIZE / 1024 / 1024:.1f}MB limit"
            )
        
        # Reset file pointer
        await file.seek(0)
        
        # Validate image
        validate_image(file)
        
        # Process image
        image = Image.open(io.BytesIO(contents))
        
        # Resize if necessary
        image = resize_image(image)
        
        # Convert to base64
        image_base64 = image_to_base64(image)
        
        # Get description prompt
        prompt = get_detailed_description_prompt(custom_prompt)
        
        # Call ChatGPT Vision API
        description = await call_chatgpt_vision(image_base64, prompt)
        
        logger.info(f"Successfully generated description for image: {file.filename}")
        
        return ImageDescriptionResponse(
            description=description,
            success=True,
            message="Description generated successfully"
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.error(f"Unexpected error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
