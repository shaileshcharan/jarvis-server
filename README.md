# Jarvis server

Personal voice assistant. The tablet screen, speech (Groq) and Claude brain run here;
a small helper on the owner's laptop performs laptop actions. Every page and socket needs a secret key.

Render settings: runtime Python, build `pip install -r requirements.txt`, start `python jarvis.py`.
Environment: JARVIS_MODE=cloud, TZ=Asia/Kolkata, JARVIS_KEY, HELPER_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY.
