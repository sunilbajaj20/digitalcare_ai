# DigitalCare AI

A Streamlit + Gemini prototype for the TechFest Junior Generative AI challenge.

## 1. Requirements
- Python 3.10+
- A Gemini API key
- Internet access for Gemini API calls

## 2. Setup

### Windows (PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your Gemini API key.

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and add your key.

## 3. Run
```bash
streamlit run app.py
```
The app opens in your browser, usually at http://localhost:8501.

## 4. Deploy to Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and the README.
2. In Streamlit Community Cloud, create a new app and select `app.py`.
3. In the app's Settings / Secrets area, add:
   ```toml
   GEMINI_API_KEY = "your_real_key"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```
4. Deploy. Never commit `.env` or your API key to GitHub.

## 5. Demo safely
Use only fictional sample conversations. Do not upload real students' private chats, names, faces, school details, phone numbers, or account handles.

## 6. Current MVP scope
- Text-based situation analysis
- Optional screenshot analysis
- Possible safety concerns and emotional impact
- Non-escalating response suggestions
- Practical next steps and trusted-adult guidance
- Simple reflection/reset activities

This is an educational prototype, not a crisis service, moderation system, or mental-health diagnostic tool.
