import os
import sys
import configparser
import re
from flask import Flask, render_template, request, jsonify, send_file
import imaplib
import email
from email.header import decode_header
import email.utils
from datetime import datetime, timedelta
import pandas as pd
import io
import zipfile
import webbrowser
from threading import Timer
import onnxruntime as ort
from transformers import AutoTokenizer
import numpy as np

# --- SMART PATH LOGIC (CORRECTED FOR PYINSTALLER INTERNAL UNPACKING) ---
if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
    base_resource_dir = getattr(sys, '_MEIPASS')
    exe_dir = os.path.dirname(sys.executable)
    template_folder = os.path.join(base_resource_dir, 'templates')
    app = Flask(__name__, template_folder=template_folder)
else:
    base_resource_dir = os.path.dirname(os.path.abspath(__file__))
    exe_dir = base_resource_dir
    app = Flask(__name__)

# --- AUTOMATIC CONFIGURATION LOADING ---
CONFIG_FILE = os.path.join(exe_dir, 'config.ini')
default_imap = ""
default_port = "993"

if os.path.exists(CONFIG_FILE):
    try:
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE)
        if 'SETTINGS' in config:
            default_imap = config['SETTINGS'].get('DEFAULT_IMAP', '')
            default_port = config['SETTINGS'].get('DEFAULT_PORT', '993')
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# NEURAL ENGINE RESOURCE RUNTIME INJECTION (POINTED TO BASE_RESOURCE_DIR)
# ─────────────────────────────────────────────────────────────────────────────
TOKENIZER_PATH = os.path.join(base_resource_dir, 'onnx_tokenizer')
MODEL_PATH = os.path.join(base_resource_dir, 'cyber_triage_model.onnx')

if not os.path.exists(MODEL_PATH):
    print("⚠️ WARNING: 'cyber_triage_model.onnx' not detected in active runtime scope paths.")
    tokenizer = None
    ort_session = None
else:
    print("🧠 Initializing Neural Inference Pipeline...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    ort_session = ort.InferenceSession(MODEL_PATH)

# --- UPDATED SEPARATED CATEGORY CONFIGURATION ARRAY ---
CLASS_MAPPING = {
    0: 'Threat / Extortion', 1: 'Fake KYC Update', 2: 'Account Block',
    3: 'Investment Scam', 4: 'QR Code Scam', 5: 'Card Fraud', 6: 'Social Media Hack',
    7: 'Phishing', 8: 'OTP Fraud', 9: 'SIM Fraud', 10: 'Job Fraud',
    11: 'Unauthorized Transaction', 12: 'Online Shopping Fraud', 13: 'Identity Theft',
    14: 'Sextortion', 15: 'Loan App Harassment', 16: 'Uncategorized',
    17: 'Account Unblock'  # Dedicated structural target layout slot
}

IFSC_BANK_MAP = {
    "SBIN": "State Bank of India", "HDFC": "HDFC Bank", "ICIC": "ICICI Bank", "BARB": "Bank of Baroda",
    "PUNB": "Punjab National Bank", "UTIB": "Axis Bank", "KKBK": "Kotak Mahindra Bank", "IBKL": "IDBI Bank",
    "IDFB": "IDFC First Bank", "PYTM": "Paytm Payments Bank", "AIRP": "Airtel Payments Bank", "MAHB": "Bank of Maharashtra"
}

def parse_header_item(msg_header):
    if not msg_header: return ""
    decoded_items = decode_header(msg_header)
    header_text = ""
    for text, encoding in decoded_items:
        if isinstance(text, bytes):
            try: header_text += text.decode(encoding or "utf-8", errors="ignore")
            except Exception: header_text += text.decode("latin-1", errors="ignore")
        else: header_text += str(text)
    return header_text

def get_email_body(msg):
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition"))
            if content_type == "text/plain" and "attachment" not in content_disposition:
                try:
                    body = part.get_payload(decode=True).decode("utf-8", errors="ignore")
                    break
                except Exception:
                    body = part.get_payload(decode=True).decode("latin-1", errors="ignore")
                    break
    else:
        try: body = msg.get_payload(decode=True).decode("utf-8", errors="ignore")
        except Exception: body = msg.get_payload(decode=True).decode("latin-1", errors="ignore")
    return body

def get_ranked_category(subject, body):
    """ Real-time category selector using a hybrid Neural + Core Safety Keyword configuration """
    combined_sequence = f"{subject} {body}".lower()
    
    # ─── CRITICAL THREAT SAFETY FILTER OVERRIDE LAYER ───
    threat_keywords = [
        "maar dunga", "mar dunga", "jaan se", "kill you", "threatening", 
        "blackmail", "extortion", "dhamki", "nude video", "viral kar"
    ]
    if any(kw in combined_sequence for kw in threat_keywords):
        return "Threat / Extortion"
        
    # ─── SEPARATED ROUTING KEYWORD ENGINE ───
    # Safely separates block text context from unblock context triggers
    if "unblock" in combined_sequence or "lien remove" in combined_sequence or "puk" in combined_sequence:
        return "Account Unblock"
    elif "block" in combined_sequence or "lien" in combined_sequence or "freeze" in combined_sequence:
        return "Account Block"

    if ort_session is None or tokenizer is None: 
        return "Uncategorized"
        
    try:
        inputs = tokenizer(f"{subject} {body}", return_tensors="np", truncation=True, max_length=256)
        onnx_inputs = {
            'input_ids': inputs['input_ids'].astype(np.int64),
            'attention_mask': inputs['attention_mask'].astype(np.int64)
        }
        onnx_outputs = ort_session.run(None, onnx_inputs)
        predicted_idx = np.argmax(onnx_outputs[0], axis=-1)[0]
        
        # Prevent neural model from bunching separated classes into index 2
        pred_label = CLASS_MAPPING.get(predicted_idx, "Uncategorized")
        if pred_label == "Account Block":
            if "unblock" in combined_sequence:
                return "Account Unblock"
        return pred_label
    except Exception:
        return "Uncategorized"

def extract_entities(text):
    acc_match = re.search(r'(?:account|acc|a/c|khata)(?:\s*(?:no|num|number)?\s*(?:is|:|-|=)?\s*)(\d{9,18})', text, re.IGNORECASE)
    account_no = acc_match.group(1) if acc_match else ""

    mob_match = re.search(r'(?:\+91|0)?\s*([6-9]\d{4}\s*\d{5}|[6-9]\d{9})', text)
    mobile_no = mob_match.group(1).replace(" ", "").replace("-", "") if mob_match else ""

    upi_match = re.search(r'[\w\.\-_]+@(?:ybl|okhdfcbank|okaxis|okicici|paytm|sbi|ibl|barodampay|upi|axl|wasbi)', text, re.IGNORECASE)
    upi_id = upi_match.group(0) if upi_match else ""

    ifsc_match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', text, re.IGNORECASE)
    ifsc_code = ifsc_match.group(0).upper() if ifsc_match else ""
    
    bank_name = "-"
    if ifsc_code:
        prefix = ifsc_code[:4]
        bank_name = IFSC_BANK_MAP.get(prefix, f"Other Branch ({prefix})")

    addr_match = re.search(r'(?:address|residence|location|pata)\s*(?::|-|=)\s*([^\n\r\t]+)', text, re.IGNORECASE)
    address = addr_match.group(1).strip() if addr_match else ""

    amt_match = re.search(r'(?:rs\.?|inr|amt|amount|rupees|loss|fraud)\s*(?:of|is|:|=)?\s*(?:rs\.?)?\s*([\d,]+(?:\s*/-|\s*rupees|\s*rs)?)\b', text, re.IGNORECASE)
    amount = ""
    if amt_match:
        amount = re.sub(r'(?i)/-|rupees|rs', '', amt_match.group(1)).strip()
    if not amount:
        amt_fallback = re.search(r'\b(\d{3,7})\s*(?:rs|/-|rupees)\b', text, re.IGNORECASE)
        amount = amt_fallback.group(1).strip() if amt_fallback else ""

    url_match = re.search(r'https?://[\w\-\.]+\.[a-z]{2,6}(?:/[\w\-\.\?\&=\+]*)*', text, re.IGNORECASE)
    phishing_link = url_match.group(0) if url_match else ""
    apk_match = re.search(r'[\w\-\.]+\.apk\b', text, re.IGNORECASE)
    apk_name = apk_match.group(0) if apk_match else ""

    ref_match = re.search(r'(?:ref|reference|txn|transaction|utr)(?:\s*(?:no|num|number)?\s*(?:is|:|-|=)?\s*)(\d{8,16})', text, re.IGNORECASE)
    reference_no = ref_match.group(1) if ref_match else ""

    sim_match = re.search(r'(?:sim|request|imsi|srn)(?:\s*(?:no|num|number|id)?\s*(?:is|:|-|=)?\s*)(\d{10,20})', text, re.IGNORECASE)
    sim_request_no = sim_match.group(1) if sim_match else ""

    tg_match = re.search(r'(?:t\.me/[\w_]+|@[\w_]{5,32}|telegram|channel)', text, re.IGNORECASE)
    scam_platform = tg_match.group(0) if tg_match else ""

    tx_match = re.search(r'(?:transaction|txn|txid|id)(?:\s*(?:no|num|id|number)?\s*(?:is|:|-|=)?\s*)([A-Z0-9]{10,24}|\d{12,18})', text, re.IGNORECASE)
    transaction_id = tx_match.group(1) if tx_match else ""
    time_match = re.search(r'\b(\d{1,2}[:\.]\d{2}\s*(?:am|pm)?|\d{2}\s*(?:hrs|hours))\b', text, re.IGNORECASE)
    txn_time_flag = time_match.group(1) if time_match else ""

    id_link_match = re.search(r'(?:facebook\.com|instagram\.com|linkedin\.com|twitter\.com|x\.com)/[\w\-\.]+', text, re.IGNORECASE)
    fake_profile = id_link_match.group(0) if id_link_match else ""
    doc_match = re.search(r'\b(aadhaar|pan|passport|voter\s*id|driving\s*license|id\s*card)\b', text, re.IGNORECASE)
    misused_doc = doc_match.group(1).upper() if doc_match else ""

    extort_match = re.search(r'(?:threat|caller|blackmail|whatsapp|call)\s*(?:from|no|number)?\s*([6-9]\d{9})\b', text, re.IGNORECASE)
    extortion_no = extort_match.group(1) if extort_match else ""
    type_match = re.search(r'\b(sextortion|morphing|video\s*call|nude|loan|threat|abuse|gaali)\b', text, re.IGNORECASE)
    threat_type = type_match.group(1).upper() if type_match else ""

    notice_match = re.search(r'(?:notice|case|lien|block|complaint)\s*(?:no|num|number|id)?\s*([A-Za-z0-9/\-_]{8,24})', text, re.IGNORECASE)
    notice_no = notice_match.group(1) if notice_match else ""
    cell_match = re.search(r'\b([\w\s]{4,20}\s*(?:cyber|cell|police|thana|station))\b', text, re.IGNORECASE)
    issuing_branch = cell_match.group(1).strip().upper() if cell_match else ""

    puk_match = re.search(r'(?:puk|unblock|puk\s*code|puk\s*number)(?:\s*(?:no|num|id|number)?\s*(?:is|:|-|=)?\s*)(\d{8})', text, re.IGNORECASE)
    unblock_token = f"PUK Caught: {puk_match.group(1)}" if puk_match else "SIM Unblock Request Action Checked"

    return (account_no, bank_name, ifsc_code, mobile_no, upi_id, address, amount, 
            phishing_link, apk_name, reference_no, sim_request_no, scam_platform,
            transaction_id, txn_time_flag, fake_profile, misused_doc, extortion_no, threat_type, notice_no, issuing_branch, unblock_token)

def generate_column_layout_for_category(df, target_cat):
    core_cols = [
        "Date Received", "Sender Address", "Subject Line", "Assigned Category", "Extracted Amount", 
        "Extracted Account No", "Bank Name", "Extracted IFSC Code", "Extracted Mobile No", 
        "Extracted UPI ID", "Extracted Address", "Complaint Content Summary"
    ]
    
    # Fully mapped dynamic forensic columns matching your individual spreadsheet variants
    if target_cat in ["Phishing", "Fake KYC Update", "QR Code Scam"]:
        extended_cols = core_cols + ["Extracted Transaction ID", "Suspicious Link / URL", "Malicious APK Name"]
    elif target_cat in ["Card Fraud", "Unauthorized Transaction", "OTP Fraud"]:
        extended_cols = core_cols + ["Extracted Transaction ID", "Transaction Reference / Reference No", "Transaction Date/Time Flag"]
    elif target_cat in ["SIM Fraud", "Mobile SIM Block"]:
        extended_cols = core_cols + ["Extracted Transaction ID", "Sim Swap Request No / IMSI Number"]
    elif target_cat in ["Investment Scam", "Job Fraud", "Online Shopping Fraud"]:
        extended_cols = core_cols + ["Fake Investment Platform / Telegram Handle"]
    elif target_cat in ["Identity Theft", "Social Media Hack"]:
        extended_cols = core_cols + ["Impersonated Profile Link", "Misused Document Type (Aadhaar/PAN)"]
    elif target_cat in ["Threat / Extortion", "Sextortion", "Loan App Harassment"]:
        extended_cols = core_cols + ["Extortion Caller Number", "Type of Threat (Sextortion/Morphing)"]
    elif target_cat in ["Account Block", "Account Unblock"]:  # Both individual categories get tracking metrics
        extended_cols = core_cols + ["Notice / Lien Mark Reference No", "Issuing Cyber Cell Branch"]
    elif target_cat == "Mobile SIM Unblock":
        extended_cols = core_cols + ["SIM Unblock Request Details / PUK Code"]
    else:
        extended_cols = core_cols
        
    return df.reindex(columns=extended_cols)

@app.route('/')
def index(): return render_template('index.html')

@app.route('/get-config', methods=['GET'])
def get_config(): return jsonify({"default_imap": default_imap, "default_port": default_port})

@app.route('/process-emails', methods=['POST'])
def process_emails():
    data = request.json or {}
    email_user, password, imap_server = data.get('email'), data.get('password'), data.get('imap_server')
    port, target_category = data.get('port', 993), data.get('category')
    custom_keyword = data.get('custom_keyword', '').strip().lower()
    start_date_str, end_date_str = data.get('start_date', '').strip(), data.get('end_date', '').strip()

    if not all([email_user, password, imap_server]): return jsonify({"error": "Missing parameters"}), 400

    try:
        mail = imaplib.IMAP4_SSL(imap_server, int(port))
        mail.login(email_user, password)
        mail.select("inbox")

        search_criteria, filter_by_date, py_start_date, py_end_date = "ALL", False, None, None
        if start_date_str or end_date_str:
            filter_by_date = True
            imap_terms = []
            if start_date_str:
                py_start_date = datetime.strptime(start_date_str, "%Y-%m-%d").date()
                imap_terms.append(f'SINCE {py_start_date.strftime("%d-%b-%Y")}')
            if end_date_str:
                py_end_date = datetime.strptime(end_date_str, "%Y-%m-%d").date()
                imap_terms.append(f'BEFORE {(py_end_date + timedelta(days=1)).strftime("%d-%b-%Y")}')
            search_criteria = " ".join(imap_terms)

        status, messages = mail.search(None, search_criteria)
        if status != "OK": return jsonify({"error": "Failed to query inbox"}), 500

        email_ids = messages[0].split()
        target_ids = email_ids[-400:] if filter_by_date else email_ids[-150:]
        parsed_data = []

        for e_id in reversed(target_ids):
            res, msg_data = mail.fetch(e_id, "(RFC822)")
            if res != "OK": continue
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    msg_date_str = msg["Date"]
                    if filter_by_date and msg_date_str:
                        try:
                            email_dt = email.utils.parsedate_to_datetime(msg_date_str).date()
                            if py_start_date and email_dt < py_start_date: continue
                            if py_end_date and email_dt > py_end_date: continue
                        except Exception: pass

                    subject = parse_header_item(msg["Subject"])
                    sender = parse_header_item(msg["From"])
                    date_ = parse_header_item(msg["Date"])
                    body = get_email_body(msg)
                    category = get_ranked_category(subject, body)
                    
                    match_found = False
                    if target_category == "All": match_found = True
                    elif target_category == "Other":
                        if custom_keyword in f"{subject} {body}".lower():
                            match_found = True
                            category = f"Custom: {custom_keyword.title()}"
                    elif category == target_category: match_found = True

                    if match_found:
                        (acc, b_name, ifsc, mob, upi, addr, amt, p_link, apk, ref, sim_id, plat, tx_id, tx_tm, f_prof, m_doc, ext_no, th_typ, not_no, cell_br, un_tok) = extract_entities(body)
                        parsed_data.append({
                            "Date Received": date_, "Sender Address": sender, "Subject Line": subject,
                            "Assigned Category": category, "Extracted Amount": amt, "Extracted Account No": acc, 
                            "Bank Name": b_name, "Extracted IFSC Code": ifsc, "Extracted Mobile No": mob, 
                            "Extracted UPI ID": upi, "Extracted Address": addr,
                            "Complaint Content Summary": body.strip(),
                            "Suspicious Link / URL": p_link, "Malicious APK Name": apk,
                            "Transaction Reference / Reference No": ref, "Sim Swap Request No / IMSI Number": sim_id,
                            "Fake Investment Platform / Telegram Handle": plat,
                            "Extracted Transaction ID": tx_id, "Transaction Date/Time Flag": tx_tm,
                            "Impersonated Profile Link": f_prof, "Misused Document Type (Aadhaar/PAN)": m_doc,
                            "Extortion Caller Number": ext_no, "Type of Threat (Sextortion/Morphing)": th_typ,
                            "Notice / Lien Mark Reference No": not_no, "Issuing Cyber Cell Branch": cell_br,
                            "SIM Unblock Request Details / PUK Code": un_tok
                        })
        mail.logout()
        return jsonify({"emails": parsed_data, "selected_category": target_category})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/process-bulk-zip', methods=['POST'])
def process_bulk_zip():
    data = request.json or {}
    email_user, password, imap_server = data.get('email'), data.get('password'), data.get('imap_server')
    port, start_date_str, end_date_str = data.get('port', 993), data.get('start_date', '').strip(), data.get('end_date', '').strip()

    if not all([email_user, password, imap_server]): return jsonify({"error": "Missing inputs"}), 400

    try:
        mail = imaplib.IMAP4_SSL(imap_server, int(port))
        mail.login(email_user, password)
        mail.select("inbox")

        search_criteria, filter_by_date, py_start_date, py_end_date = "ALL", False, None, None
        if start_date_str or end_date_str:
            filter_by_date = True
            imap_terms = []
            if start_date_str:
                py_start_date = datetime.strptime(start_date_str, "%Y-%m-%d").date()
                imap_terms.append(f'SINCE {py_start_date.strftime("%d-%b-%Y")}')
            if end_date_str:
                py_end_date = datetime.strptime(end_date_str, "%Y-%m-%d").date()
                imap_terms.append(f'BEFORE {(py_end_date + timedelta(days=1)).strftime("%d-%b-%Y")}')
            search_criteria = " ".join(imap_terms)

        status, messages = mail.search(None, search_criteria)
        if status != "OK": return jsonify({"error": "Failed to map parameters"}), 500

        email_ids = messages[0].split()
        target_ids = email_ids[-400:] if filter_by_date else email_ids[-150:]
        
        bulk_buckets = {cat: [] for cat in CLASS_MAPPING.values()}

        for e_id in reversed(target_ids):
            res, msg_data = mail.fetch(e_id, "(RFC822)")
            if res != "OK": continue
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    msg_date_str = msg["Date"]
                    if filter_by_date and msg_date_str:
                        try:
                            email_dt = email.utils.parsedate_to_datetime(msg_date_str).date()
                            if py_start_date and email_dt < py_start_date: continue
                            if py_end_date and email_dt > py_end_date: continue
                        except Exception: pass

                    subject = parse_header_item(msg["Subject"])
                    sender = parse_header_item(msg["From"])
                    date_ = parse_header_item(msg["Date"])
                    body = get_email_body(msg)
                    category = get_ranked_category(subject, body)

                    (acc, b_name, ifsc, mob, upi, addr, amt, p_link, apk, ref, sim_id, plat, tx_id, tx_tm, f_prof, m_doc, ext_no, th_typ, not_no, cell_br, un_tok) = extract_entities(body)
                    row_entry = {
                        "Date Received": date_, "Sender Address": sender, "Subject Line": subject,
                        "Assigned Category": category, "Extracted Amount": amt, "Extracted Account No": acc, 
                        "Bank Name": b_name, "Extracted IFSC Code": ifsc, "Extracted Mobile No": mob, 
                        "Extracted UPI ID": upi, "Extracted Address": addr, "Complaint Content Summary": body.strip(),
                        "Suspicious Link / URL": p_link, "Malicious APK Name": apk,
                        "Transaction Reference / Reference No": ref, "Sim Swap Request No / IMSI Number": sim_id,
                        "Fake Investment Platform / Telegram Handle": plat,
                        "Extracted Transaction ID": tx_id, "Transaction Date/Time Flag": tx_tm,
                        "Impersonated Profile Link": f_prof, "Misused Document Type (Aadhaar/PAN)": m_doc,
                        "Extortion Caller Number": ext_no, "Type of Threat (Sextortion/Morphing)": th_typ,
                        "Notice / Lien Mark Reference No": not_no, "Issuing Cyber Cell Branch": cell_br,
                        "SIM Unblock Request Details / PUK Code": un_tok
                    }
                    if category in bulk_buckets: bulk_buckets[category].append(row_entry)
                    else: bulk_buckets["Uncategorized"].append(row_entry)

        mail.logout()
        zip_buffer = io.BytesIO()
        has_data = False

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for cat_name, rows in bulk_buckets.items():
                if not rows: continue
                has_data = True
                df_raw = pd.DataFrame(rows)
                df_formatted = generate_column_layout_for_category(df_raw, cat_name)
                
                excel_buffer = io.BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    df_formatted.to_excel(writer, index=False, sheet_name='Evidence Report')
                excel_buffer.seek(0)
                
                clean_filename = f"Complaints_{cat_name.replace(' / ', '_').replace(' ', '_')}.xlsx"
                zip_file.writestr(clean_filename, excel_buffer.getvalue())

        if not has_data: return jsonify({"error": "No data available."}), 404

        zip_buffer.seek(0)
        return send_file(zip_buffer, mimetype="application/zip", as_attachment=True, download_name="Dynamic_Cyber_Triage_Reports.zip")
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/download-excel', methods=['POST'])
def download_excel():
    try:
        req_data = request.json or {}
        emails_list = req_data.get('emails', [])
        target_cat = req_data.get('category', 'All')
        
        df_raw = pd.DataFrame(emails_list)
        df_formatted = generate_column_layout_for_category(df_raw, target_cat)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df_formatted.to_excel(writer, index=False, sheet_name='Filtered Case Sheet')
        output.seek(0)
        return send_file(output, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", as_attachment=True, download_name="complaints_report.xlsx")
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def open_browser(): webbrowser.open_new("http://127.0.0.1:5000/")

if __name__ == '__main__':
    Timer(1.5, open_browser).start()
    app.run(port=5000)