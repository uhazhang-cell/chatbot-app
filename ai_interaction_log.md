### Task: Project Setup
**Prompt:** "Set up the Week 10 assignment folder with the required Streamlit files and starter structure."
**AI Suggestion:** Created `app.py`, `requirements.txt`, `memory.json`, `ai_interaction_log.md`, `chats/`, `.streamlit/config.toml`, `.streamlit/secrets.toml`, and `link.txt`.
**My Modifications & Reflections:** I still need to add my real Hugging Face token to `secrets.toml`, create a virtual environment locally, and test the app before submission.

### Task: Core Chat Application
**Prompt:** "Build a ChatGPT-style Streamlit app with Hugging Face API integration, multi-turn chat UI, sidebar chat management, and JSON chat persistence."
**AI Suggestion:** Implemented a Streamlit chat app using `st.chat_message`, `st.chat_input`, `st.sidebar`, per-chat JSON files in `chats/`, session state for active chat management, and graceful API error handling.
**My Modifications & Reflections:** I should test creating, switching, reopening, and deleting chats to confirm the behavior matches the rubric.

### Task: Response Streaming
**Prompt:** "Add token-by-token response streaming using the Hugging Face Inference Router SSE format."
**AI Suggestion:** Added `stream=True` to the request, parsed SSE `data:` lines, streamed chunks with `st.write_stream()`, and inserted a short delay so the effect is visible.
**My Modifications & Reflections:** I need to verify that the model actually streams in my environment and that the full final response is saved correctly to chat history.

### Task: User Memory
**Prompt:** "Add persistent user memory that extracts personal traits from user messages, stores them in `memory.json`, displays them in the sidebar, and uses them in future responses."
**AI Suggestion:** Added a second API call for memory extraction, merged results into `memory.json`, displayed saved memory in a sidebar expander, and injected saved memory into the system prompt.
**My Modifications & Reflections:** I should test with facts like my name, preferences, and interests to confirm extraction and personalization work consistently.

### Task: Secrets And Local Verification
**Prompt:** "Add the Hugging Face token to Streamlit secrets, create the virtual environment, install dependencies, and verify the API connection."
**AI Suggestion:** Updated `.streamlit/secrets.toml`, created `.venv`, installed `streamlit` and `requests`, checked Python compilation, and ran a live Hugging Face API smoke test that returned a successful response.
**My Modifications & Reflections:** The local setup is complete. I still need to deploy the app on Streamlit Community Cloud and paste the final public URL into `link.txt`.
