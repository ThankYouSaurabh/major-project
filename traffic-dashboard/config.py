"""
Configuration file for Traffic Analysis Dashboard
Modify these settings to customize the application behavior
"""

import os

# Flask Configuration
class Config:
    """Base configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # Upload settings
    UPLOAD_FOLDER = 'uploads'
    OUTPUT_FOLDER = 'outputs'
    TEMP_FOLDER = 'temp'
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
    
    # YOLOv8 Model Configuration
    YOLO_MODEL = 'yolov8n.pt'  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    DEFAULT_MODEL_SIZE = 640   # Default image size for inference
    DEFAULT_CONFIDENCE = 0.5   # Default confidence threshold
    
    # Vehicle Classes (COCO dataset indices)
    VEHICLE_CLASSES = {
        2: 'car',
        3: 'motorcycle', 
        5: 'bus',
        7: 'truck'
    }
    
    # OCR Configuration
    OCR_ENGINE = 'easyocr'  # Options: 'easyocr', 'pytesseract'
    OCR_LANGUAGES = ['en']
    OCR_GPU = True  # Use GPU for OCR if available
    
    # Default timestamp ROI (x, y, width, height)
    # Adjust these values based on where timestamp appears in your videos
    TIMESTAMP_ROI = (0, 0, 400, 100)  # Top-left corner
    
    # Processing Configuration
    ENABLE_TRACKING = True
    TRACKER_TYPE = 'bytetrack.yaml'  # Options: 'bytetrack.yaml', 'botsort.yaml'
    
    # Video Output Configuration
    OUTPUT_CODEC = 'mp4v'  # Output video codec
    OUTPUT_FPS = None  # None = use source FPS
    
    # Performance Settings
    BATCH_SIZE = 1  # Number of frames to process at once
    
    # Zone Configuration
    MIN_ZONES = 2  # Minimum zones required for processing
    DEFAULT_ZONE_COLORS = [
        '#FF0000',  # Red
        '#0000FF',  # Blue
        '#00FF00',  # Green
        '#FFFF00',  # Yellow
        '#FF00FF',  # Magenta
        '#00FFFF',  # Cyan
        '#FFA500',  # Orange
        '#800080',  # Purple
    ]
    
    # Report Configuration
    EXCEL_ENGINE = 'openpyxl'
    INCLUDE_RAW_DATA = True
    INCLUDE_SUMMARY = True
    
    # Session Configuration (for production, use Redis)
    SESSION_TYPE = 'filesystem'  # Options: 'filesystem', 'redis'
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour
    
    # Logging
    LOG_LEVEL = 'INFO'  # Options: 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    LOG_FILE = 'traffic_dashboard.log'


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    
    # Use environment variables for sensitive data
    SECRET_KEY = os.environ.get('SECRET_KEY')
    
    # Use Redis for sessions in production
    SESSION_TYPE = 'redis'
    REDIS_URL = os.environ.get('REDIS_URL') or 'redis://localhost:6379/0'
    
    # Enable SSL
    PREFERRED_URL_SCHEME = 'https'


class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DEBUG = True
    UPLOAD_FOLDER = 'test_uploads'
    OUTPUT_FOLDER = 'test_outputs'


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


# Advanced Configuration Options
class AdvancedConfig:
    """
    Advanced configuration for fine-tuning
    """
    
    # YOLOv8 Inference Parameters
    YOLO_PARAMS = {
        'conf': 0.5,        # Confidence threshold
        'iou': 0.7,         # IoU threshold for NMS
        'max_det': 300,     # Maximum detections per image
        'classes': [2, 3, 5, 7],  # Vehicle classes only
        'agnostic_nms': False,    # Class-agnostic NMS
        'augment': False,   # Augmented inference
        'half': True,       # Half precision (FP16)
    }
    
    # Tracking Parameters
    TRACKING_PARAMS = {
        'persist': True,    # Persist tracks between frames
        'tracker': 'bytetrack.yaml',
    }
    
    # Zone Detection Parameters
    ZONE_PARAMS = {
        'min_points': 3,    # Minimum points for a valid polygon
        'max_points': 20,   # Maximum points for a polygon
        'buffer_distance': 0,  # Buffer around polygon (in pixels)
    }
    
    # OCR Parameters
    OCR_PARAMS = {
        'easyocr': {
            'detail': 0,
            'paragraph': False,
            'min_size': 10,
        },
        'pytesseract': {
            'config': '--psm 7',  # Single line text
            'lang': 'eng',
        }
    }
    
    # Performance Tuning
    PERFORMANCE = {
        'use_gpu': True,
        'gpu_id': 0,
        'num_workers': 4,
        'prefetch_factor': 2,
    }
    
    # Video Processing
    VIDEO_PROCESSING = {
        'resize_factor': 1.0,  # Resize video (1.0 = no resize)
        'start_frame': 0,      # Start processing from frame N
        'end_frame': None,     # End at frame N (None = process all)
        'frame_step': 1,       # Process every Nth frame
    }
    
    # Output Formatting
    OUTPUT_FORMAT = {
        'draw_boxes': True,
        'draw_zones': True,
        'draw_labels': True,
        'draw_tracks': True,
        'box_thickness': 2,
        'font_scale': 0.5,
        'zone_alpha': 0.3,  # Zone transparency (0-1)
    }


# Helper function to get configuration
def get_config(config_name=None):
    """
    Get configuration object
    
    Args:
        config_name: Configuration name ('development', 'production', 'testing')
                    If None, uses FLASK_ENV environment variable
    
    Returns:
        Configuration object
    """
    if config_name is None:
        config_name = os.environ.get('FLASK_ENV', 'development')
    
    return config.get(config_name, config['default'])


# Usage examples:
if __name__ == '__main__':
    # Example: Get development config
    dev_config = get_config('development')
    print(f"Debug mode: {dev_config.DEBUG}")
    print(f"Upload folder: {dev_config.UPLOAD_FOLDER}")
    print(f"Max file size: {dev_config.MAX_CONTENT_LENGTH / (1024*1024)}MB")
    
    # Example: Access advanced config
    print(f"\nYOLO Confidence: {AdvancedConfig.YOLO_PARAMS['conf']}")
    print(f"Zone transparency: {AdvancedConfig.OUTPUT_FORMAT['zone_alpha']}")
