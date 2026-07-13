import os
import numpy as np

try:
    import onnxruntime as ort
    from transformers import AutoTokenizer
    print("✅ Libraries imported successfully!")
except ImportError as e:
    print(f"❌ Dependency Error: {e}")
    print("Run: pip install onnxruntime transformers")
    exit()

# Define paths
model_path = "cyber_triage_model.onnx"
model_data_path = "cyber_triage_model.onnx.data"
tokenizer_path = "onnx_tokenizer"

print("\n📁 Checking files in your current directory...")
print(f"Model File (.onnx) Exists: {os.path.exists(model_path)}")
print(f"Weights File (.onnx.data) Exists: {os.path.exists(model_data_path)}")
print(f"Tokenizer Folder Exists: {os.path.exists(tokenizer_path)}")

if not (os.path.exists(model_path) and os.path.exists(tokenizer_path)):
    print("\n❌ Stop: Missing required files in this folder. Cannot load model.")
    exit()

try:
    print("\n🧠 Loading Tokenizer and ONNX Model into memory...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    session = ort.InferenceSession(model_path)
    print("✅ Model loaded perfectly without structural errors!")
    
    # ─── TEST SAMPLE INFERENCE ───
    test_email = "Main tujhe maar dunga"
    print(f"\n📝 Running test inference on phrase: '{test_email}'")
    
    inputs = tokenizer(test_email, return_tensors="np", truncation=True, max_length=256)
    onnx_inputs = {
        'input_ids': inputs['input_ids'].astype(np.int64),
        'attention_mask': inputs['attention_mask'].astype(np.int64)
    }
    
    outputs = session.run(None, onnx_inputs)
    predicted_idx = np.argmax(outputs[0], axis=-1)[0]
    
    CLASS_MAPPING = {
        0: 'Threat / Extortion', 1: 'Fake KYC Update', 2: 'Account Block / Unblock',
        3: 'Investment Scam', 4: 'QR Code Scam', 5: 'Card Fraud', 6: 'Social Media Hack',
        7: 'Phishing', 8: 'OTP Fraud', 9: 'SIM Fraud', 10: 'Job Fraud',
        11: 'Unauthorized Transaction', 12: 'Online Shopping Fraud', 13: 'Identity Theft',
        14: 'Sextortion', 15: 'Loan App Harassment', 16: 'Uncategorized'
    }
    
    print(f"🎯 Prediction Index Outcome: {predicted_idx}")
    print(f"🏷️ Predicted Label: {CLASS_MAPPING.get(predicted_idx, 'Unknown')}")

except Exception as e:
    print(f"❌ Runtime Exception during execution: {e}")