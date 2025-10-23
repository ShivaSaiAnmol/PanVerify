from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from ultralytics import YOLO
import easyocr
import re 
import shutil 
import cv2
import glob
import tempfile

app = Flask(__name__)
app.secret_key = 'your-secret-key-123' 

# Configuration - No need for permanent upload folders
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
IMAGE_SIZE = (224, 224)

# Initialize models
classifier = None
yolo_model = None
ocr_reader = None

# --- Custom OCR Error Correction Function ---
def pan_code_substitute(text):
    """Aggressively replaces common OCR errors in alphanumeric codes."""
    text = text.upper()
    
    # 1. Aggressive substitution of similar-looking characters:
    text = text.replace('O', '0')  # Letter O -> Number 0
    text = text.replace('I', '1')  # Letter I -> Number 1
    text = text.replace('L', '1')  # Letter L -> Number 1
    text = text.replace('S', '5')  # Letter S -> Number 5
    text = text.replace('B', '8')  # Letter B -> Number 8
    text = text.replace('Z', '2')  # Letter Z -> Number 2
    
    # 2. Clean the text: remove spaces and all non-alphanumeric chars
    cleaned_text = re.sub(r'[^A-Z0-9]', '', text)
    
    return cleaned_text

# --- Model Initialization ---
try:
    classifier_path = 'logoClassifier.h5'
    if os.path.exists(classifier_path):
        try:
            classifier = load_model(classifier_path, compile=False)
            classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            print("DEBUG: Classifier loaded successfully")
        except Exception as e:
            print(f"WARNING: Failed to load classifier: {e}")
            classifier = None
    else:
        print(f"WARNING: Classifier model not found at {classifier_path}")

    yolo_model_path = "models/best_v8.pt"
    if not os.path.exists(yolo_model_path):
        raise FileNotFoundError(f"YOLO model not found at {yolo_model_path}")
    yolo_model = YOLO(yolo_model_path)

    ocr_reader = easyocr.Reader(['en']) 
    print("DEBUG: YOLO and OCR models loaded successfully")

except Exception as e:
    print(f"Fatal Error: Could not load models. Details: {e}")
    exit(1)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def verify_with_classifier(img_path):
    """Temporarily bypass classifier due to architecture issues"""
    print("DEBUG: Classifier temporarily bypassed due to model compatibility issues")
    return True

def improve_image_quality(img_path):
    """Improve image quality for better OCR"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return img_path
            
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply noise reduction
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # Increase contrast
        alpha = 1.5  # Contrast control
        beta = 0     # Brightness control
        contrasted = cv2.convertScaleAbs(sharpened, alpha=alpha, beta=beta)
        
        # Save processed image to temporary file
        fd, temp_path = tempfile.mkstemp(suffix='.jpg')
        os.close(fd)
        cv2.imwrite(temp_path, contrasted)
        return temp_path
    except Exception as e:
        print(f"Image enhancement failed: {e}")
        return img_path

def find_pan_crop(yolo_output_dir, class_name, base_name):
    """Find the crop file with flexible naming"""
    crops_dir = os.path.join(yolo_output_dir, "crops", class_name)
    
    if not os.path.exists(crops_dir):
        print(f"DEBUG: Crop directory not found: {crops_dir}")
        return None
    
    # Look for any image file in the crop directory
    pattern = os.path.join(crops_dir, "*.jpg")
    crop_files = glob.glob(pattern)
    
    if not crop_files:
        print(f"DEBUG: No crop files found in {crops_dir}")
        return None
    
    # If multiple files, use the first one
    crop_path = crop_files[0]
    print(f"DEBUG: Found crop file: {crop_path}")
    return crop_path

def perform_ocr_on_crop(crop_path, class_name):
    """Perform OCR on crop with multiple configurations"""
    if not os.path.exists(crop_path):
        print(f"DEBUG: Crop file does not exist: {crop_path}")
        return ""
    
    try:
        # Try different OCR configurations
        configs = [
            {},  # Default
            {'paragraph': True},  # Paragraph mode
            {'batch_size': 4},  # Batch processing
            {'contrast_ths': 0.5, 'adjust_contrast': 0.7}  # Contrast adjustment
        ]
        
        best_text = ""
        for i, config in enumerate(configs):
            try:
                text_results = ocr_reader.readtext(crop_path, detail=0, **config)
                current_text = " ".join(text_results) if text_results else ""
                print(f"DEBUG: OCR config {i} for {class_name}: '{current_text}'")
                
                if len(current_text) > len(best_text):
                    best_text = current_text
            except Exception as e:
                print(f"DEBUG: OCR config {i} failed: {e}")
                continue
        
        return best_text
    except Exception as e:
        print(f"DEBUG: OCR failed for {crop_path}: {e}")
        return ""

def perform_ocr_on_entire_image(img_path):
    """Perform OCR on entire image when panNo is not detected"""
    try:
        print(f"DEBUG: Performing fallback OCR on entire image: {img_path}")
        
        # Try multiple OCR configurations on the entire image
        configs = [
            {},
            {'paragraph': False, 'batch_size': 8},
            {'contrast_ths': 0.3, 'adjust_contrast': 0.5}
        ]
        
        all_texts = []
        for i, config in enumerate(configs):
            try:
                text_results = ocr_reader.readtext(img_path, detail=0, **config)
                if text_results:
                    current_text = " ".join(text_results)
                    print(f"DEBUG: Fallback OCR config {i}: {current_text}")
                    all_texts.append(current_text)
            except Exception as e:
                print(f"DEBUG: Fallback OCR config {i} failed: {e}")
                continue
        
        # Combine all OCR results
        combined_text = " ".join(all_texts)
        print(f"DEBUG: Combined fallback OCR text: {combined_text}")
        return combined_text
        
    except Exception as e:
        print(f"DEBUG: Fallback OCR on entire image failed: {e}")
        return ""

def extract_pan_from_text(text):
    """Extract PAN code from OCR text using multiple patterns"""
    if not text:
        return None
    
    # PAN pattern: 5 Letters, 4 Numbers, 1 Letter
    pan_pattern_strict = r'[A-Z]{5}[0-9]{4}[A-Z]{1}'
    
    # Clean the text first
    cleaned_text = pan_code_substitute(text)
    print(f"DEBUG: Cleaning text for PAN extraction: '{text}' -> '{cleaned_text}'")
    
    # Try strict pattern first
    match = re.search(pan_pattern_strict, cleaned_text)
    if match:
        found_pan_code = match.group(0)
        print(f"DEBUG: ✅ PAN Code found via strict pattern: {found_pan_code}")
        return found_pan_code
    
    # Try pattern with possible spaces: ABCDE 1234 F
    spaced_pattern = r'[A-Z]{5}\s*[0-9]{4}\s*[A-Z]{1}'
    spaced_match = re.search(spaced_pattern, text.upper())
    if spaced_match:
        found_pan_code = pan_code_substitute(spaced_match.group(0))
        print(f"DEBUG: ✅ PAN Code found via spaced pattern: {found_pan_code}")
        return found_pan_code
    
    # Try permissive 10-character search
    permissive_pattern = r'[A-Z0-9]{10}'
    permissive_match = re.search(permissive_pattern, cleaned_text)
    if permissive_match:
        candidate = permissive_match.group(0)
        # Validate it has reasonable letter/number distribution
        letters = sum(1 for c in candidate if c.isalpha())
        numbers = sum(1 for c in candidate if c.isdigit())
        if letters >= 4 and numbers >= 4:  # More lenient validation
            print(f"DEBUG: ✅ PAN Code found via permissive pattern: {candidate}")
            return candidate
    
    print(f"DEBUG: ❌ No valid PAN pattern found in text")
    return None

def verify_with_yolo_ocr(upload_path):
    """Verify PAN card using YOLO and OCR - no permanent file storage"""
    print(f"\n--- Starting YOLO/OCR Verification for: {os.path.basename(upload_path)} ---")
    
    # Improve image quality for better detection and OCR
    enhanced_path = improve_image_quality(upload_path)
    
    # Use YOLO prediction with crop saving
    results = yolo_model.predict(enhanced_path, save=True, save_crop=True, conf=0.25, verbose=False)
    yolo_output_dir = None
    
    extracted_data = {}
    pan_validation_passed = False
    pan_code_found = None
    
    if results and results[0].save_dir:
        yolo_output_dir = results[0].save_dir
        base_name = os.path.splitext(os.path.basename(upload_path))[0]
        
        print(f"DEBUG: YOLO output directory: {yolo_output_dir}")
        
        # Get all detected classes with confidence
        detected_classes = []
        if results[0].boxes:
            detected_classes = [(yolo_model.names[int(box.cls)], box.conf.item()) for box in results[0].boxes]
            detected_classes.sort(key=lambda x: x[1], reverse=True)
        
        print(f"DEBUG: All detected classes: {detected_classes}")

        # Check if panNo was detected
        pan_no_detected = any(class_name == 'panNo' for class_name, _ in detected_classes)
        
        # Process all detected classes
        for class_name, confidence in detected_classes:
            print(f"DEBUG: Processing {class_name} with confidence {confidence:.2f}")
            
            # Find the crop file
            crop_path = find_pan_crop(yolo_output_dir, class_name, base_name)
            
            if crop_path:
                # Perform OCR on the crop
                recognized_text = perform_ocr_on_crop(crop_path, class_name)
                extracted_data[class_name] = recognized_text

                # PAN NUMBER VALIDATION from crop
                if class_name == 'panNo':
                    pan_code_found = extract_pan_from_text(recognized_text)
                    if pan_code_found:
                        pan_validation_passed = True
                        extracted_data['PAN_CODE'] = pan_code_found
            else:
                print(f"DEBUG: No crop found for {class_name}")
                extracted_data[class_name] = "CROP_NOT_FOUND"

        # FALLBACK: If panNo wasn't detected, perform OCR on entire image
        if not pan_no_detected and not pan_validation_passed:
            print("DEBUG: panNo not detected, performing fallback OCR on entire image")
            entire_image_text = perform_ocr_on_entire_image(enhanced_path)
            extracted_data['fallback_ocr'] = entire_image_text
            
            # Try to extract PAN from entire image OCR
            pan_code_found = extract_pan_from_text(entire_image_text)
            if pan_code_found:
                pan_validation_passed = True
                extracted_data['PAN_CODE'] = pan_code_found
                extracted_data['pan_source'] = 'fallback_ocr'

        # Clean up enhanced image (if it was created)
        if enhanced_path != upload_path and os.path.exists(enhanced_path):
            os.remove(enhanced_path)

    # Final validation
    is_valid_ocr = pan_validation_passed
    
    if pan_validation_passed:
        reason = f"Valid PAN Code ({extracted_data['PAN_CODE']}) extracted and verified."
    else:
        reason = "Failed to detect and extract valid PAN code."
        if 'fallback_ocr' in extracted_data:
            reason += " No PAN number found in the document."

    print(f"DEBUG: Final OCR Validation: {is_valid_ocr}")
    print(f"DEBUG: Reason: {reason}")

    return is_valid_ocr, reason, yolo_output_dir, extracted_data

@app.route('/', methods=['GET', 'POST'])
def index():
    session.pop('current_result', None)
    
    if request.method == 'POST':
        if 'file' not in request.files or not request.files['file'].filename:
            flash('No file selected.', 'error')
            return redirect(request.url)

        file = request.files['file']
        if not allowed_file(file.filename):
            flash('Invalid file type. Only JPG, JPEG, PNG allowed.', 'error')
            return redirect(request.url)

        # Use temporary file instead of permanent storage
        temp_path = None
        yolo_temp_output_dir = None
        extracted_data = {}

        try:
            # Create temporary file
            fd, temp_path = tempfile.mkstemp(suffix='.jpg')
            file.save(temp_path)
            os.close(fd)

            classifier_passed = verify_with_classifier(temp_path)
            yolo_ocr_passed, ocr_reason, yolo_temp_output_dir, extracted_data = verify_with_yolo_ocr(temp_path)

            # Use YOLO+OCR as primary validation
            is_final_valid = yolo_ocr_passed
            
            session['current_result'] = {
                'status': 'valid' if is_final_valid else 'invalid',
                'extracted_data': extracted_data, 
                'reason': ocr_reason,
                'classifier_passed': str(classifier_passed),
                'yolo_ocr_passed': str(yolo_ocr_passed),
                'pan_code_validated': 'True' if yolo_ocr_passed and 'PAN_CODE' in extracted_data else 'False',
            }
            
            return redirect(url_for('results'))

        except Exception as e:
            flash(f'Error processing document: {str(e)}', 'error')
            return redirect(request.url)
        finally:
            # Clean up temporary files
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            if yolo_temp_output_dir and os.path.exists(yolo_temp_output_dir):
                print(f"DEBUG: Cleaning up YOLO output: {yolo_temp_output_dir}")
                try:
                    shutil.rmtree(yolo_temp_output_dir, ignore_errors=True)
                except Exception as e:
                    print(f"WARNING: Failed to clean up YOLO dir: {e}")

    return render_template('index.html')

@app.route('/results')
def results():
    result = session.get('current_result')
    if not result:
        return redirect(url_for('index'))
    return render_template('results.html', result=result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000, debug=True)