Run the dev test loop for beat-dance-tracker. Follow these steps in order:

1. **Check if the backend is running** by hitting `http://localhost:8000/api/dev/linda-mujer` with curl. If it's not up, start it using the **Bash tool with `run_in_background: true`** from the `backend/` directory:
   ```
   cd /Users/donassamongkol/repos/Don-Assamongkol1/beat-dance-tracker/backend && source venv/bin/activate && uvicorn main:app --reload 2>&1 | tee /tmp/beat-tracker.log
   ```
   Then poll `http://localhost:8000/api/dev/linda-mujer` with curl until it responds (up to ~15s) before proceeding.

2. **Check if the frontend is running** by curling `http://localhost:5173`. If it's not up, start it using the **Bash tool with `run_in_background: true`** from the `frontend/` directory:
   ```
   cd /Users/donassamongkol/repos/Don-Assamongkol1/beat-dance-tracker/frontend && npm run dev
   ```
   Then poll `http://localhost:5173` with curl until it responds before proceeding.

3. **Open the test video** in the browser:
   ```
   open -n "http://localhost:5173?dev=linda-mujer"
   ```

- `?dev=linda-mujer` — loads `linda-mujer.mov`, auto-enables foot tracking at **10s** duration