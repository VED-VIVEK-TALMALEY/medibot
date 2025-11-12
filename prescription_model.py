import cv2
import numpy as np
import pytesseract
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import json
from typing import Dict, List, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Tesseract path for Windows (if needed)
# Try common Windows installation paths and also check PATH
if os.name == 'nt':  # Windows
    # First, try to find tesseract in PATH
    import shutil
    tesseract_in_path = shutil.which('tesseract')
    
    if tesseract_in_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_in_path
        logger.info(f"Tesseract found in PATH at: {tesseract_in_path}")
    else:
        # Try common Windows installation paths
        tesseract_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            r'C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe'.format(os.getenv('USERNAME', '')),
            r'C:\Tesseract-OCR\tesseract.exe',
        ]
        
        found = False
        for path in tesseract_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                logger.info(f"Tesseract found at: {path}")
                found = True
                break
        
        if not found:
            logger.error("Tesseract OCR is NOT installed or not found!")
            logger.error("Please install from: https://github.com/UB-Mannheim/tesseract/wiki")
            logger.error("Or manually set: pytesseract.pytesseract.tesseract_cmd = r'C:\\Path\\To\\tesseract.exe'")

class PrescriptionDetector:
    """
    A comprehensive model for detecting and classifying medical prescriptions.
    Can distinguish between handwritten and typed prescriptions and extract relevant information.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.classification_model = None
        self.text_extraction_model = None
        self.label_encoder = LabelEncoder()
        
        # Initialize OCR configurations
        # For handwritten: use PSM 11 (sparse text), PSM 7 (single line), or PSM 13 (raw line)
        # PSM 11 works better for handwriting with irregular spacing
        self.handwritten_config = r'--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,-() /'
        self.typed_config = r'--oem 3 --psm 6'
        
        # Medical prescription keywords for validation - enhanced for printed prescriptions
        self.medical_keywords = [
            'prescription', 'medication', 'dosage', 'mg', 'ml', 'tablet', 'capsule', 'tab', 'cap',
            'twice daily', 'once daily', 'as needed', 'prn', 'doctor', 'physician', 'dr.',
            'pharmacy', 'rx', 'sig', 'take', 'with food', 'without food', 'before food', 'after food',
            'morning', 'night', 'noon', 'evening', 'syrup', 'syr', 'injection', 'inj',
            'days', 'duration', 'follow up', 'advice', 'patient', 'temperature', 'bp', 'blood pressure'
        ]
        
        # Try to load trained model first, then fallback to building new one
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        elif os.path.exists('trained_prescription_model.keras'):
            self.load_model('trained_prescription_model.keras')
        else:
            self.build_model()
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess prescription image for analysis.
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to standard size for model input
            target_size = (224, 224)
            resized_image = cv2.resize(image_rgb, target_size)
            
            # Normalize pixel values
            normalized_image = resized_image.astype(np.float32) / 255.0
            
            return normalized_image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            return None
    
    def extract_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract features that help distinguish handwritten from typed text.
        """
        features = {}
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Contour analysis
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        features['contour_count'] = len(contours)
        
        # Text line analysis
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, horizontal_kernel)
        features['horizontal_line_density'] = np.sum(horizontal_lines > 0) / (horizontal_lines.shape[0] * horizontal_lines.shape[1])
        
        # Character spacing analysis
        # Use morphological operations to detect character spacing
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)
        features['character_spacing_variance'] = np.var(dilated)
        
        # Stroke width analysis
        # Handwritten text typically has more variable stroke widths
        distance_transform = cv2.distanceTransform(255 - gray, cv2.DIST_L2, 5)
        features['stroke_width_variance'] = np.var(distance_transform)
        
        return features
    
    def build_model(self):
        """
        Build the classification model for handwritten vs typed detection.
        """
        # Input layer
        inputs = keras.Input(shape=(224, 224, 3), name='image')
        
        # Convolutional layers for feature extraction
        x = layers.Conv2D(32, 3, activation='relu')(inputs)
        x = layers.MaxPooling2D(2)(x)
        
        x = layers.Conv2D(64, 3, activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
        
        x = layers.Conv2D(128, 3, activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
        
        x = layers.Conv2D(256, 3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers for classification
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer (handwritten: 0, typed: 1)
        outputs = layers.Dense(2, activation='softmax', name='classification')(x)
        
        self.classification_model = keras.Model(inputs, outputs)
        
        # Compile model
        self.classification_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Classification model built successfully")
    
    def extract_text(self, image_path: str, prescription_type: str) -> str:
        """
        Extract text from prescription using appropriate OCR configuration.
        Enhanced for better handwritten text recognition.
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not read image: {image_path}")
                return ""
            
            # Enhanced preprocessing for handwritten text
            if prescription_type == 'handwritten':
                # Convert to grayscale
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                
                # Resize if image is too small (helps with OCR accuracy)
                height, width = gray.shape
                if height < 300 or width < 300:
                    scale = max(300/height, 300/width)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                
                # Apply adaptive thresholding for better handwriting recognition
                # This helps with varying ink intensity in handwritten text
                adaptive_thresh = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                    cv2.THRESH_BINARY, 11, 2
                )
                
                # Try multiple OCR configs for handwritten text and combine results
                configs = [
                    r'--oem 3 --psm 11',  # Sparse text - best for handwriting
                    r'--oem 3 --psm 7',   # Single line
                    r'--oem 3 --psm 13',  # Raw line
                ]
                
                all_text = []
                for config in configs:
                    try:
                        text = pytesseract.image_to_string(adaptive_thresh, config=config)
                        if text.strip():
                            all_text.append(text.strip())
                    except Exception as e:
                        logger.debug(f"OCR config {config} failed: {e}")
                        continue
                
                # Also try with original grayscale
                try:
                    text_orig = pytesseract.image_to_string(gray, config=r'--oem 3 --psm 11')
                    if text_orig.strip():
                        all_text.append(text_orig.strip())
                except:
                    pass
                
                # Combine results, removing duplicates
                combined_text = '\n'.join(all_text)
                # Remove duplicate lines
                lines = combined_text.split('\n')
                unique_lines = []
                seen = set()
                for line in lines:
                    line_clean = line.strip()
                    if line_clean and line_clean.lower() not in seen:
                        unique_lines.append(line_clean)
                        seen.add(line_clean.lower())
                
                result = '\n'.join(unique_lines)
                logger.info(f"Extracted {len(unique_lines)} lines from handwritten prescription")
                return result
            else:
                # Typed text - standard processing
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                # Denoise for typed text
                gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
                text = pytesseract.image_to_string(gray, config=self.typed_config)
                return text.strip()
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error extracting text: {e}")
            if 'tesseract' in error_msg.lower():
                logger.error("Tesseract OCR is not installed. Please install it from: https://github.com/UB-Mannheim/tesseract/wiki")
            return ""
    
    def classify_prescription_elements(self, text: str) -> Dict[str, List[str]]:
        """
        Classify extracted text into prescription elements.
        Enhanced to detect printed prescription formats.
        """
        elements = {
            'medications': [],
            'dosages': [],
            'instructions': [],
            'patient_info': [],
            'doctor_info': [],
            'other': []
        }
        
        lines = text.split('\n')
        
        # Medication patterns for printed prescriptions
        medication_patterns = [
            r'\b(tab|tablet|cap|capsule|syrup|syr|inj|injection|drop|drops|cream|gel|ointment)\b',
            r'\b\d+\s*(mg|ml|gm|g)\b',  # Dosage in line
            r'\b\d+\s*(morning|night|noon|aft|evening|daily)\b',  # Timing in line
        ]
        
        import re
        
        current_medication = None
        current_dosage = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            line_lower = line.lower()
            
            # Check for medication names - enhanced patterns
            # Patterns: TAB. MEDICINE NAME, CAP. MEDICINE NAME, etc.
            if re.search(r'\b(tab|tablet|cap|capsule|syr|syrup|inj|injection)\.?\s+', line_lower, re.IGNORECASE):
                # This looks like a medication line
                elements['medications'].append(line)
                current_medication = line
                
                # Extract dosage if present in same line
                if any(keyword in line_lower for keyword in ['morning', 'night', 'noon', 'aft', 'evening', 'before food', 'after food', 'with food']):
                    elements['dosages'].append(line)
                    current_dosage = line
                elif re.search(r'\d+\s*(mg|ml|gm|g)', line_lower):
                    elements['dosages'].append(line)
                    current_dosage = line
            
            # Check for medication indicators
            elif any(keyword in line_lower for keyword in ['mg', 'ml', 'tablet', 'capsule', 'syrup', 'tab.', 'cap.', 'syr.']):
                elements['medications'].append(line)
                current_medication = line
            
            # Check for dosages (standalone)
            elif any(char.isdigit() for char in line) and any(keyword in line_lower for keyword in ['mg', 'ml', 'times', 'daily', 'morning', 'night', 'before food', 'after food', 'with food']):
                elements['dosages'].append(line)
                current_dosage = line
            
            # Check for instructions
            elif any(keyword in line_lower for keyword in ['take', 'with', 'without', 'food', 'water', 'twice', 'once', 'daily', 'avoid', 'follow']):
                elements['instructions'].append(line)
            
            # Check for duration patterns (e.g., "10 Days", "Tot:20 Tab")
            elif re.search(r'\d+\s*(days?|weeks?|months?)', line_lower) or 'tot:' in line_lower:
                if current_dosage:
                    elements['dosages'].append(line)
                else:
                    elements['instructions'].append(line)
            
            # Check for patient info
            elif any(keyword in line_lower for keyword in ['patient', 'name', 'age', 'dob', 'date of birth', 'id:', 'temperature', 'bp', 'blood pressure']):
                elements['patient_info'].append(line)
            
            # Check for doctor info
            elif any(keyword in line_lower for keyword in ['dr.', 'doctor', 'physician', 'md', 'signature', 'm.b.b.s', 'clinic', 'registration']):
                elements['doctor_info'].append(line)
            
            else:
                elements['other'].append(line)
        
        # Post-process: Clean up medications list
        # Remove duplicates and merge related lines
        unique_medications = []
        seen = set()
        for med in elements['medications']:
            med_clean = med.strip()
            # Extract just the medicine name part (before dosage info)
            if '.' in med_clean:
                parts = med_clean.split('.', 1)
                if len(parts) > 1:
                    med_name = parts[0].strip() + '. ' + parts[1].split()[0] if parts[1].split() else parts[1].strip()
                    if med_name.lower() not in seen:
                        unique_medications.append(med_clean)
                        seen.add(med_name.lower())
                else:
                    if med_clean.lower() not in seen:
                        unique_medications.append(med_clean)
                        seen.add(med_clean.lower())
            else:
                if med_clean.lower() not in seen:
                    unique_medications.append(med_clean)
                    seen.add(med_clean.lower())
        
        elements['medications'] = unique_medications
        
        return elements
    
    def validate_prescription(self, text: str) -> Dict[str, any]:
        """
        Validate if the extracted text appears to be a medical prescription.
        """
        validation_result = {
            'is_valid_prescription': False,
            'confidence_score': 0.0,
            'medical_keywords_found': [],
            'validation_issues': []
        }
        
        text_lower = text.lower()
        
        # Check for medical keywords
        found_keywords = [keyword for keyword in self.medical_keywords if keyword in text_lower]
        validation_result['medical_keywords_found'] = found_keywords
        
        # Calculate confidence score based on keyword presence
        keyword_score = len(found_keywords) / len(self.medical_keywords)
        
        # Check for prescription-specific patterns
        has_medication = any(keyword in text_lower for keyword in ['mg', 'ml', 'tablet', 'capsule'])
        has_instructions = any(keyword in text_lower for keyword in ['take', 'twice', 'once', 'daily'])
        has_dosage = any(char.isdigit() for char in text) and any(keyword in text_lower for keyword in ['mg', 'ml'])
        
        pattern_score = sum([has_medication, has_instructions, has_dosage]) / 3
        
        # Overall confidence score
        validation_result['confidence_score'] = (keyword_score + pattern_score) / 2
        
        # Determine if valid prescription
        validation_result['is_valid_prescription'] = validation_result['confidence_score'] > 0.3
        
        # Add validation issues
        if not has_medication:
            validation_result['validation_issues'].append("No medication information found")
        if not has_instructions:
            validation_result['validation_issues'].append("No dosage instructions found")
        if len(found_keywords) < 3:
            validation_result['validation_issues'].append("Insufficient medical terminology")
        
        return validation_result
    
    def predict_prescription_type(self, image_path: str) -> Dict[str, any]:
        """
        Predict whether a prescription is handwritten or typed.
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path)
            if processed_image is None:
                return {'error': 'Could not process image'}
            
            # Extract features
            features = self.extract_features(processed_image)
            
            # For now, use a simple heuristic-based approach
            # In a real implementation, you would use the trained model
            
            # Heuristic: Analyze text characteristics
            image = cv2.imread(image_path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Enhanced preprocessing for better detection
            # Apply adaptive thresholding for better feature extraction
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # Try OCR with different configurations for both types
            try:
                handwritten_text = pytesseract.image_to_string(
                    adaptive_thresh, 
                    config=r'--oem 3 --psm 11'
                )
            except:
                handwritten_text = ""
            
            try:
                typed_text = pytesseract.image_to_string(
                    gray, 
                    config=self.typed_config
                )
            except:
                typed_text = ""
            
            # Analyze text characteristics
            handwritten_score = self._analyze_text_characteristics(handwritten_text)
            typed_score = self._analyze_text_characteristics(typed_text)
            
            # Enhanced detection logic - prioritize image features
            # Higher stroke variance and edge density indicate handwriting
            is_handwritten_feature = (
                features['stroke_width_variance'] > 0.08 and 
                features['edge_density'] > 0.12
            )
            
            # Determine type based on scores and features
            if is_handwritten_feature or (handwritten_score > typed_score and handwritten_score > 0.3):
                prescription_type = 'handwritten'
                confidence = min(0.95, max(handwritten_score, 0.6))
            else:
                prescription_type = 'typed'
                confidence = min(0.95, max(typed_score, 0.6))
            
            return {
                'prescription_type': prescription_type,
                'confidence': confidence,
                'features': features,
                'handwritten_score': handwritten_score,
                'typed_score': typed_score
            }
            
        except Exception as e:
            logger.error(f"Error predicting prescription type: {e}")
            return {'error': str(e)}
    
    def _analyze_text_characteristics(self, text: str) -> float:
        """
        Analyze text characteristics to determine if it's handwritten or typed.
        """
        if not text.strip():
            return 0.0
        
        score = 0.0
        
        # Check for irregular spacing (handwritten characteristic)
        lines = text.split('\n')
        line_lengths = [len(line.strip()) for line in lines if line.strip()]
        if line_lengths:
            length_variance = np.var(line_lengths)
            score += min(0.3, length_variance / 100)
        
        # Check for irregular character spacing
        words = text.split()
        word_lengths = [len(word) for word in words]
        if word_lengths:
            word_variance = np.var(word_lengths)
            score += min(0.3, word_variance / 50)
        
        # Check for mixed case (handwritten often has inconsistent capitalization)
        mixed_case_ratio = sum(1 for c in text if c.islower()) / len(text) if text else 0
        if 0.3 < mixed_case_ratio < 0.7:  # Mixed case suggests handwritten
            score += 0.2
        
        # Check for punctuation irregularities
        punctuation_count = sum(1 for c in text if c in '.,!?;:')
        if punctuation_count > 0:
            punctuation_ratio = punctuation_count / len(text)
            if punctuation_ratio < 0.05:  # Less punctuation suggests handwritten
                score += 0.2
        
        return min(1.0, score)
    
    def analyze_prescription(self, image_path: str) -> Dict[str, any]:
        """
        Complete analysis of a prescription image.
        """
        try:
            # Predict prescription type
            type_prediction = self.predict_prescription_type(image_path)
            if 'error' in type_prediction:
                return type_prediction
            
            prescription_type = type_prediction['prescription_type']
            
            # Extract text
            extracted_text = self.extract_text(image_path, prescription_type)
            
            # Classify prescription elements
            elements = self.classify_prescription_elements(extracted_text)
            
            # Validate prescription
            validation = self.validate_prescription(extracted_text)
            
            return {
                'prescription_type': prescription_type,
                'type_confidence': type_prediction['confidence'],
                'extracted_text': extracted_text,
                'elements': elements,
                'validation': validation,
                'features': type_prediction.get('features', {}),
                'analysis_timestamp': str(np.datetime64('now'))
            }
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error analyzing prescription: {e}")
            if 'tesseract' in error_msg.lower():
                return {
                    'error': 'Tesseract OCR is not installed or not found in PATH.\n\nINSTALLATION REQUIRED:\n1. Download Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki\n2. Install to: C:\\Program Files\\Tesseract-OCR\\\n3. Restart your Flask server\n\nAfter installation, the code will auto-detect Tesseract.'
                }
            return {'error': str(e)}
    
    def save_model(self, model_path: str):
        """
        Save the trained model.
        """
        if self.classification_model:
            self.classification_model.save(model_path)
            logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str):
        """
        Load a pre-trained model.
        """
        try:
            self.classification_model = keras.models.load_model(model_path)
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.build_model()

# Example usage and testing
if __name__ == "__main__":
    # Initialize the prescription detector
    detector = PrescriptionDetector()
    
    # Example: Analyze a prescription image
    # result = detector.analyze_prescription("path/to/prescription.jpg")
    # print(json.dumps(result, indent=2))
    
    print("PrescriptionDetector initialized successfully!")
    print("Use detector.analyze_prescription(image_path) to analyze prescription images.")
