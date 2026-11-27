# HalluCheck PRO - Run & Deploy Guide

## A) Run on your laptop (SQLite, no database setup)
    pip install torch            # or the CPU build: pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    streamlit run app_pro.py
Open http://localhost:8501 -> "Create account". **The FIRST account you create becomes the admin.**
Data is stored in `hallucheck.db` in the same folder.

## B) Free permanent database (PostgreSQL on Neon) - 5 minutes
1. Go to https://neon.tech -> sign up -> create a project.
2. Copy the connection string (looks like `postgresql://user:pass@ep-xxx.neon.tech/neondb?sslmode=require`).
3. Use it as the `DATABASE_URL` secret (see below). Tables are created automatically on first run.
Why: free hosts erase local files on restart, so users would vanish. Neon keeps them.

Test it locally first:
    Windows (cmd):   set DATABASE_URL=postgresql://...      then   streamlit run app_pro.py
    Linux / Mac:     DATABASE_URL="postgresql://..." streamlit run app_pro.py

## C) Deploy free on Hugging Face Spaces (16 GB RAM, public https link)
1. Create account at https://huggingface.co -> New Space -> SDK: **Docker** -> hardware: CPU basic (free).
2. Upload ALL files from this folder (app_pro.py, db.py, requirements.txt, Dockerfile, README.md, .gitignore)
   using "Files -> Add file -> Upload files", or with git.
3. Space -> Settings -> **Variables and secrets** -> New secret:
       Name: DATABASE_URL     Value: (your Neon connection string)
4. The first build takes ~10-15 minutes (it downloads the AI models once). After that the site is live at
   https://YOUR-USERNAME-YOUR-SPACE.hf.space
5. Open it, create the FIRST account immediately (it becomes admin). Then share the link.

Note: free Spaces go to sleep after inactivity and wake up on the next visit (takes ~1 minute).
Streamlit Community Cloud (1 GB RAM) is NOT recommended for these AI models - it will run out of memory.

## D) Where do I see users' progress?
Log in with the admin account -> **🛠️ Admin** tab: total users, new sign-ups, active users, checks per day,
every user's activity, recent checks, CSV export, and user removal.
Normal users see only their own **My History** and **My Progress**.
