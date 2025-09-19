# Cell Site Smart Auditor — Groq-enabled Starter

This starter project verifies fueling records against vehicle GPS logs and optionally generates natural-language audits using Groq LLM.

## Files
- data_pipeline.py      : load_data(), snap_and_aggregate(), verify_fuel_entries()
- rag_engine.py         : build_index(), retrieve(), generate_audit_with_groq()
- app.py                : Streamlit app (deploy to Hugging Face Spaces)
- sample_data/          : sample CSVs (fuel_sites, vehicle_gps_logs, alarm_logs)
- requirements.txt

## Run locally (recommended for testing)
1. Create virtual env and activate:
   - Windows: `python -m venv venv` & `.env\Scripts\Activate`
   - Mac/Linux: `python3 -m venv venv` & `source venv/bin/activate`
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Run Streamlit:
   ```bash
   streamlit run app.py
   ```

## Deploy on Hugging Face Spaces
- Create a Streamlit Space and push this repo.
- Add `GROQ_API_KEY` to Space Secrets (Settings → Secrets) for Groq generation.

## Notes
- Do NOT include your real API keys in code. Use Streamlit Secrets or environment variables.
- The Groq model used in `rag_engine.py` is set to `llama-3.3-70b-versatile` — ensure your org/tier supports it or change model name if needed.
