from typing import Optional
from pydantic import BaseModel


class ImageDescriptionResponse(BaseModel):
    description: str
    success: bool
    message: Optional[str] = None

class ImageDescriptionRequest(BaseModel):
    image_base64: str
    custom_prompt: Optional[str] = None
