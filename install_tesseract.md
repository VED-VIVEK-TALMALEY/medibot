# How to Install Tesseract OCR on Windows

## Quick Install Steps:

1. **Download Tesseract:**
   - Go to: https://github.com/UB-Mannheim/tesseract/wiki
   - Download the latest installer (e.g., `tesseract-ocr-w64-setup-5.x.x.exe`)

2. **Install:**
   - Run the installer
   - **IMPORTANT:** Note the installation path (usually `C:\Program Files\Tesseract-OCR\`)
   - Install to default location for easiest setup

3. **Add to PATH (Optional but Recommended):**
   - Open System Properties → Environment Variables
   - Add `C:\Program Files\Tesseract-OCR\` to your PATH
   - Restart your terminal/IDE

4. **Verify Installation:**
   - Open a new terminal/command prompt
   - Type: `tesseract --version`
   - Should show version number if installed correctly

## Alternative: If Tesseract is already installed elsewhere

If Tesseract is installed but not in PATH, the code will try to auto-detect it.
Otherwise, you can manually set the path in `prescription_model.py`:
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Your\Path\To\tesseract.exe'
```

