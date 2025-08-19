"""
Download script for all required models for AI Emotion Platform
"""

import os
import urllib.request
from transformers import (
    pipeline, 
    Wav2Vec2FeatureExtractor, 
    AutoModelForAudioClassification
)

def download_models():
    print("🚀 Starting AI models download...")
    
    # 1. Text emotion analysis models
    print("\n📝 Downloading text emotion analysis models...")
    try:
        print("   • j-hartmann/emotion-english-distilroberta-base")
        pipeline('text-classification', 
                model='j-hartmann/emotion-english-distilroberta-base')
        
        print("   • cardiffnlp/twitter-roberta-base-emotion")
        pipeline('text-classification', 
                model='cardiffnlp/twitter-roberta-base-emotion')
        
        print("   • cardiffnlp/twitter-roberta-base-sentiment-latest")
        pipeline('text-classification', 
                model='cardiffnlp/twitter-roberta-base-sentiment-latest')
        
        print("   ✅ Text models downloaded successfully")
    except Exception as e:
        print(f"   ❌ Error downloading text models: {e}")
    
    # 2. Audio emotion analysis models
    print("\n🎵 Downloading audio emotion analysis models...")
    try:
        print("   • facebook/wav2vec2-base (Feature Extractor)")
        Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')
        
        print("   • facebook/wav2vec2-base (Audio Classification)")
        AutoModelForAudioClassification.from_pretrained('facebook/wav2vec2-base')
        
        print("   ✅ Audio models downloaded successfully")
    except Exception as e:
        print(f"   ❌ Error downloading audio models: {e}")
    
    # 3. OpenCV face detection file
    print("\n👁️ Downloading face detection file...")
    cascade_file = 'haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_file):
        try:
            url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
            urllib.request.urlretrieve(url, cascade_file)
            print("   ✅ haarcascade_frontalface_default.xml downloaded")
        except Exception as e:
            print(f"   ❌ Error downloading cascade file: {e}")
    else:
        print("   ✅ haarcascade_frontalface_default.xml already exists")
    
    # 4. Image emotion analysis model
    print("\n🖼️ Downloading image emotion analysis model...")
    emotion_model_file = '_mini_XCEPTION.102-0.66.hdf5'
    if not os.path.exists(emotion_model_file):
        try:
            url = 'https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5'
            urllib.request.urlretrieve(url, emotion_model_file)
            print("   ✅ _mini_XCEPTION.102-0.66.hdf5 downloaded")
        except Exception as e:
            print(f"   ❌ Error downloading image emotion model: {e}")
    else:
        print("   ✅ _mini_XCEPTION.102-0.66.hdf5 already exists")
    
    print("\n🎉 Model download completed!")
    print("\n📋 Summary of downloaded models:")
    print("   • j-hartmann/emotion-english-distilroberta-base (66M parameters)")
    print("   • cardiffnlp/twitter-roberta-base-emotion (125M parameters)")
    print("   • cardiffnlp/twitter-roberta-base-sentiment-latest")
    print("   • facebook/wav2vec2-base (95M parameters)")
    print("   • haarcascade_frontalface_default.xml")
    print("   • _mini_XCEPTION.102-0.66.hdf5 (0.66M parameters)")

if __name__ == "main":
    download_models()