# 🛡️ Cyber Email Filter

An AI-powered email triage and classification system designed to automate the segregation of cybercrime complaint emails received by the Cyber Crime Superintendent of Police (SP) office.

The system connects securely to the official email inbox using the Internet Message Access Protocol (IMAP), retrieves incoming complaint emails, and uses an AI-powered text classification model based on **MuRIL (Multilingual Representations for Indian Languages)** to categorize each email into predefined cybercrime complaint categories. This enables investigators to quickly identify the nature of complaints, prioritize cases, and streamline the complaint handling process.

---

# 📖 Project Overview

Cyber Crime Cells receive a large number of complaint emails every day. These emails may report a variety of cyber incidents, making manual sorting both time-consuming and error-prone.

This project automates the initial complaint triage process by:

1. Securely connecting to the official complaint mailbox using **IMAP**.
2. Retrieving incoming complaint emails.
3. Extracting the subject and email content.
4. Preprocessing and tokenizing the text.
5. Using a fine-tuned **MuRIL** model (deployed in **ONNX Runtime**) to classify each complaint.
6. Displaying the predicted complaint category to help investigators efficiently organize and process incoming cases.

The system is designed as a decision-support tool to reduce manual effort and improve the speed and consistency of complaint categorization.

---

# 🎯 Complaint Categories

The AI model classifies complaint emails into categories such as:

* 🚨 Threat
* 💰 Scam / Online Fraud
* 🎣 Phishing
* 💳 Unauthorized Transaction
* 🔒 Account Block
* 🔓 Account Unblock Request
* 📱 OTP Fraud
* 👤 Identity Theft
* 📞 SIM Related Fraud
* 📧 Email Account Compromise
* 📱 Social Media Account Compromise
* 🏦 Banking Fraud
* ❓ Other Cybercrime Complaints

The category list can be extended as additional complaint types are identified.

---

# ⚙️ System Workflow

```text
Cyber Crime SP Mailbox
          │
          ▼
Secure IMAP Connection
          │
          ▼
Retrieve Incoming Emails
          │
          ▼
Extract Subject & Email Body
          │
          ▼
Text Preprocessing
          │
          ▼
MuRIL Tokenizer
          │
          ▼
Fine-Tuned MuRIL Model (ONNX Runtime)
          │
          ▼
Complaint Category Prediction
          │
          ▼
Display Categorized Emails
          │
          ▼
Officer Review & Further Investigation
```

---

# ✨ Key Features

* Secure email retrieval using IMAP.
* Automatic fetching of complaint emails from the official mailbox.
* AI-powered multilingual complaint classification.
* Fine-tuned MuRIL model optimized for cybercrime complaint categorization.
* ONNX Runtime for efficient and fast inference.
* Support for multilingual complaint emails, including Indian languages.
* Automatic segregation of emails based on complaint category.
* Lightweight web interface for reviewing classified emails.
* Configurable application settings.
* Large AI model managed using Git Large File Storage (Git LFS).

---

# 🧠 AI Model

The classification engine is based on a fine-tuned **MuRIL (Multilingual Representations for Indian Languages)** transformer model.

To improve inference speed and deployment efficiency, the trained model has been exported to the **ONNX** format and executed using **ONNX Runtime**.

This architecture provides:

* Fast inference performance
* Lower memory usage
* Support for multilingual complaint text
* Efficient deployment without requiring the original training framework

---

# 🎯 Intended Use

This system is intended to assist Cyber Crime Cell personnel by automating the initial categorization of complaint emails. It serves as a decision-support tool that helps investigators organize incoming complaints more efficiently. The AI-generated category should be reviewed by authorized personnel before any investigative or administrative action is taken.
