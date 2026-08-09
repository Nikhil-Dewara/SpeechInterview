# SpeechInterview

An AI-powered voice interviewer that conducts real-time screening interviews and evaluates candidate responses through natural voice conversations.

## Overview

SpeechInterview is designed to automate the initial interview screening process using AI-powered voice interactions. It enables candidates to participate in real-time interviews while collecting and processing their responses for evaluation.

## Key Features

* 🎙️ Real-time voice-based interviews
* 🤖 AI-powered interviewer
* 💬 Natural conversational interaction
* 📝 Automated candidate response processing
* 📊 Interview screening and evaluation
* ☁️ Cloud deployment support with Modal

## Tech Stack

* **Python**
* **AI / LLM**
* **Voice / Speech Processing**
* **Modal**
* **PostgreSQL**
* **FastAPI** *(if used in the project)*

## Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nikhil-Dewara/SpeechInterview.git
cd SpeechInterview
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file and add the required API keys and configuration values.

### 6. Run the application

Use the appropriate Python entry point for the interview application.

## Deployment

The application can be deployed using Modal.

Authenticate with Modal:

```bash
modal token new
```

Deploy the application:

```bash
modal deploy interview_llm.py
```

## Repository

GitHub: https://github.com/Nikhil-Dewara/SpeechInterview
