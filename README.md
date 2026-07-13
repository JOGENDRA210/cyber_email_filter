# Cyber Email Filter

An AI-powered cyber complaint email classification application built with **Python**, **ONNX Runtime**, and **Flask**. The application classifies cybercrime-related emails into predefined categories using a trained ONNX model and provides an easy-to-use interface for analysis.

---

## Features

* AI-powered cyber complaint classification
* ONNX Runtime inference for fast predictions
* Simple web-based interface
* Packaged executable support
* Configurable application settings
* Large AI model managed with Git LFS

---

## Project Structure

```text
cyber_email_filter/
├── app.py
├── config.ini
├── templates/
├── onnx_tokenizer/
├── cyber_triage_model.onnx
├── cyber_triage_model.onnx.data
├── test_model.py
├── requirements.txt
└── README.md
```

---

## Prerequisites

* Python 3.10 or later
* Git
* Git LFS

Install Git LFS once:

```bash
git lfs install
```

---

## Clone the Repository

```bash
git clone https://github.com/JOGENDRA210/cyber_email_filter.git
cd cyber_email_filter
```

After cloning, download the LFS-managed model files:

```bash
git lfs pull
```

---

## Create a Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python app.py
```

The application will start locally. Open the URL shown in the terminal using your web browser.

---

## Model Information

This project uses an ONNX model for cyber complaint classification.

The model file is stored using **Git Large File Storage (Git LFS)**. If the application reports that the model file is missing, run:

```bash
git lfs pull
```

---

## Build Executable (Optional)

If using PyInstaller:

```bash
pyinstaller app.spec
```

The executable will be generated in the `dist/` directory.

---

## Technologies Used

* Python
* Flask
* ONNX Runtime
* Git LFS
* HTML
* CSS

---

## License

Specify your preferred license before public release.
