---
description: How to set up the local DSPy environment
---

# Setup Local DSPy Environment

This workflow guides you through setting up the local development environment for DSPy with Ollama.

## Prerequisites

1.  **Install Ollama**: Download and install from [ollama.com](https://ollama.com).
2.  **Pull Model**: Ensure you have the phi3.5 model (or your preferred model) pulled.
    ```powershell
    ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
    ```

## Steps

1.  **Create a Virtual Environment** (Recommended)
    ```powershell
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```

2.  **Install Dependencies**
    ```powershell
    pip install -r requirements.txt
    # If sqlite-utils fails on Python 3.13, you can ignore it for now or install dspy-ai directly:
    # pip install dspy-ai
    ```

3.  **Verify Configuration**
    Ensure `agent/dspy_config.py` exists and points to your local Ollama instance.

4.  **Run Verification**
    ```powershell
    python verify_dspy.py
    ```
