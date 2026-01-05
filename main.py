"""
FastAPI Backend for Car Image Classification
Run with: uvicorn main:app --reload
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import timm
from torchvision import transforms, datasets
from PIL import Image
from pathlib import Path
import io
from typing import List, Dict
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
CHECKPOINT_PATH = r'C:\Users\Sujal\OneDrive\Desktop\vision-transformers\checkpoints\best_model.pth'
DATA_DIR = 'C:/Users/Sujal/OneDrive/Desktop/vision-transformers/processed_cars'
MODEL_NAME = 'vit_small_patch16_224'
NUM_CLASSES = 196

# Initialize FastAPI app
app = FastAPI(
    title="Car Classifier API",
    description="AI-powered car image classification using Vision Transformer",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and class names
model = None
device = None
class_names = None
transform = None


def load_class_names(data_dir: str) -> List[str]:
    """Load class names from training data folder structure"""
    train_dir = Path(data_dir) / 'train'
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found at {train_dir}")
    
    temp_dataset = datasets.ImageFolder(root=train_dir)
    return temp_dataset.classes


def load_model():
    """Load the trained model and class names"""
    global model, device, class_names, transform
    
    logger.info("Loading model and class names...")
    
    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load class names
    class_names = load_class_names(DATA_DIR)
    logger.info(f"Loaded {len(class_names)} class names")
    
    # Load model
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES
    )
    
    # Load trained weights
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    val_acc = checkpoint.get('val_acc', 'N/A')
    logger.info(f"Model loaded successfully! Validation Accuracy: {val_acc}")
    
    # Setup image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    logger.info("Model initialization complete!")


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        load_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Car Classifier API",
        "status": "running",
        "model": MODEL_NAME,
        "num_classes": NUM_CLASSES,
        "device": str(device)
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "classes_loaded": class_names is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict car class from uploaded image
    
    Args:
        file: Uploaded image file
    
    Returns:
        JSON with predicted class and top-5 predictions
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            
            # Get top-5 predictions
            top5_probs, top5_indices = probs.topk(5, dim=1)
            top5_probs = top5_probs.squeeze().cpu().numpy()
            top5_indices = top5_indices.squeeze().cpu().numpy()
        
        # Format results
        top5_predictions = [
            {
                "rank": i + 1,
                "class": class_names[idx],
                "probability": float(prob * 100)
            }
            for i, (idx, prob) in enumerate(zip(top5_indices, top5_probs))
        ]
        
        result = {
            "success": True,
            "predicted_car": class_names[top5_indices[0]],
            "confidence": float(top5_probs[0] * 100),
            "top5_predictions": top5_predictions
        }
        
        logger.info(f"Prediction: {result['predicted_car']} ({result['confidence']:.2f}%)")
        return JSONResponse(content=result)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/classes")
async def get_classes():
    """Get list of all available car classes"""
    if class_names is None:
        raise HTTPException(status_code=503, detail="Classes not loaded")
    
    return {
        "total_classes": len(class_names),
        "classes": class_names
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)