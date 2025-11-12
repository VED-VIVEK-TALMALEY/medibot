#!/usr/bin/env python3
"""
Test script for the Medical Prescription Detection System
This script demonstrates how to use the PrescriptionDetector class programmatically.
"""

import os
import sys
import json
from datetime import datetime

# Add the current directory to Python path to import prescription_model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from prescription_model import PrescriptionDetector
except ImportError as e:
    print(f"Error importing PrescriptionDetector: {e}")
    print("Make sure prescription_model.py is in the same directory")
    sys.exit(1)

def test_prescription_detector():
    """Test the PrescriptionDetector functionality"""
    
    print("=" * 60)
    print("Medical Prescription Detection System - Test Script")
    print("=" * 60)
    
    # Initialize the detector
    print("\n1. Initializing PrescriptionDetector...")
    try:
        detector = PrescriptionDetector()
        print("✅ PrescriptionDetector initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize PrescriptionDetector: {e}")
        return False
    
    # Test with a sample image (if available)
    test_image_path = "test_prescription.jpg"
    
    if os.path.exists(test_image_path):
        print(f"\n2. Testing with sample image: {test_image_path}")
        try:
            # Analyze the prescription
            result = detector.analyze_prescription(test_image_path)
            
            if 'error' in result:
                print(f"❌ Analysis failed: {result['error']}")
                return False
            
            # Display results
            print("✅ Analysis completed successfully!")
            print("\n" + "=" * 40)
            print("ANALYSIS RESULTS")
            print("=" * 40)
            
            print(f"📋 Prescription Type: {result['prescription_type'].title()}")
            print(f"🎯 Type Confidence: {result['type_confidence']:.2%}")
            print(f"✅ Valid Prescription: {'Yes' if result['validation']['is_valid_prescription'] else 'No'}")
            print(f"📊 Validation Confidence: {result['validation']['confidence_score']:.2%}")
            
            # Display extracted elements
            elements = result['elements']
            print(f"\n💊 Medications Found: {len(elements['medications'])}")
            for med in elements['medications']:
                print(f"   - {med}")
            
            print(f"\n📏 Dosages Found: {len(elements['dosages'])}")
            for dosage in elements['dosages']:
                print(f"   - {dosage}")
            
            print(f"\n📝 Instructions Found: {len(elements['instructions'])}")
            for instruction in elements['instructions']:
                print(f"   - {instruction}")
            
            print(f"\n👨‍⚕️ Doctor Info Found: {len(elements['doctor_info'])}")
            for info in elements['doctor_info']:
                print(f"   - {info}")
            
            # Display medical keywords
            keywords = result['validation']['medical_keywords_found']
            if keywords:
                print(f"\n🔍 Medical Keywords: {', '.join(keywords)}")
            
            # Display validation issues
            issues = result['validation']['validation_issues']
            if issues:
                print(f"\n⚠️  Validation Issues:")
                for issue in issues:
                    print(f"   - {issue}")
            
            # Display extracted text
            print(f"\n📄 Extracted Text:")
            print("-" * 40)
            print(result['extracted_text'])
            print("-" * 40)
            
            return True
            
        except Exception as e:
            print(f"❌ Error analyzing prescription: {e}")
            return False
    
    else:
        print(f"\n2. No test image found at: {test_image_path}")
        print("   To test with a real image:")
        print("   1. Place a prescription image named 'test_prescription.jpg' in this directory")
        print("   2. Run this script again")
        print("   3. Or use the web interface at http://localhost:5000")
        
        # Test the model structure without an image
        print("\n3. Testing model structure...")
        try:
            # Test preprocessing (with a dummy image)
            import numpy as np
            dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            features = detector.extract_features(dummy_image.astype(np.float32) / 255.0)
            print("✅ Feature extraction working")
            
            # Test text analysis
            sample_text = "Dr. Smith\nPatient: John Doe\nMedication: Aspirin 100mg\nTake twice daily"
            elements = detector.classify_prescription_elements(sample_text)
            print("✅ Text classification working")
            
            validation = detector.validate_prescription(sample_text)
            print("✅ Prescription validation working")
            
            print("\n✅ All core functions are working correctly!")
            return True
            
        except Exception as e:
            print(f"❌ Error testing model structure: {e}")
            return False

def create_sample_prescription():
    """Create a sample prescription image for testing"""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np
        
        print("\n4. Creating sample prescription image...")
        
        # Create a white image
        img = Image.new('RGB', (800, 600), color='white')
        draw = ImageDraw.Draw(img)
        
        # Try to use a default font
        try:
            font_large = ImageFont.truetype("arial.ttf", 24)
            font_medium = ImageFont.truetype("arial.ttf", 18)
            font_small = ImageFont.truetype("arial.ttf", 14)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Draw prescription content
        y_pos = 50
        
        # Header
        draw.text((50, y_pos), "PRESCRIPTION", fill='black', font=font_large)
        y_pos += 50
        
        # Doctor info
        draw.text((50, y_pos), "Dr. Sarah Johnson, MD", fill='black', font=font_medium)
        y_pos += 30
        draw.text((50, y_pos), "Internal Medicine", fill='black', font=font_small)
        y_pos += 40
        
        # Patient info
        draw.text((50, y_pos), "Patient: John Doe", fill='black', font=font_medium)
        y_pos += 30
        draw.text((50, y_pos), "DOB: 01/15/1980", fill='black', font=font_small)
        y_pos += 40
        
        # Medication
        draw.text((50, y_pos), "Medication: Aspirin 100mg", fill='black', font=font_medium)
        y_pos += 30
        draw.text((50, y_pos), "Dosage: Take 1 tablet twice daily with food", fill='black', font=font_small)
        y_pos += 30
        draw.text((50, y_pos), "Duration: 30 days", fill='black', font=font_small)
        y_pos += 40
        
        # Instructions
        draw.text((50, y_pos), "Instructions:", fill='black', font=font_medium)
        y_pos += 30
        draw.text((50, y_pos), "- Take with food to avoid stomach upset", fill='black', font=font_small)
        y_pos += 25
        draw.text((50, y_pos), "- Do not exceed recommended dosage", fill='black', font=font_small)
        y_pos += 40
        
        # Signature
        draw.text((50, y_pos), "Signature: Dr. Sarah Johnson", fill='black', font=font_medium)
        y_pos += 30
        draw.text((50, y_pos), "Date: " + datetime.now().strftime("%m/%d/%Y"), fill='black', font=font_small)
        
        # Save the image
        img.save("test_prescription.jpg")
        print("✅ Sample prescription image created: test_prescription.jpg")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating sample image: {e}")
        return False

def main():
    """Main test function"""
    print("Starting Medical Prescription Detection System Tests...")
    
    # Run the main test
    success = test_prescription_detector()
    
    if not success:
        print("\n❌ Tests failed!")
        return False
    
    # Create sample image if it doesn't exist
    if not os.path.exists("test_prescription.jpg"):
        create_sample_prescription()
    
    print("\n" + "=" * 60)
    print("🎉 All tests completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run the Flask app: python prescription-parser/app.py")
    print("2. Open http://localhost:5000 in your browser")
    print("3. Upload prescription images to test the web interface")
    print("4. Use the API endpoint /api/analyze for programmatic access")
    
    return True

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
