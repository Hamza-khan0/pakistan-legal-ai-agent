# Daftar · Local case workspace

Use one trusted workstation, Python 3.11 and Node 24. From the root with the virtual environment active, run

```powershell
python -m pip install -r legal_ai/requirements.txt
npm ci --prefix web
npm run build --prefix web
python -m legal_ai.app
```

Open [Daftar](http://127.0.0.1:8765). Create the first account immediately on a trusted machine. Choose a 2–48 character username using ASCII letters, digits, underscore, dot or hyphen and a 12–256 character password. Registration closes after setup. To provision another private workspace, stop the server, run `python -m legal_ai.app --add-user username` and restart. Existing CLI runs have no web owner and remain separate.

## Workflow

- Create a case. Set its jurisdiction, upload documents and check file names before sending the first message. Intake supports PDF, DOCX, text, Markdown, JPEG and PNG up to 500 MB each. Scans require Tesseract. Use trusted files only. The first message locks the document set and jurisdiction. Archiving only changes the list.
- Enter facts and objectives. Sending starts the existing [LangGraph system](system.md) and can incur provider charges. Configure the ignored .env, local model bundles and [retrieval indexes](hybrid.md) first. Only send material authorized for that provider. The application polls stage events every 1.2 seconds. Answer requests for clarification in the same thread. Retry resumes stopped graph checkpoints. Review interrupted turns before retrying since provider calls can repeat.
- Ask follow-ups in Research. Each new report keeps its original Markdown. Save edits explicitly before leaving the tab. Export downloads the current editor contents and marks changed copies unverified. Changes do not revise model evidence or trigger verification.
- Choose a report in Authorities to inspect excerpts, available full indexed text, source links and excluded records. Model-predicted stance requires review. Feedback may target original paragraph IDs or authority IDs. Each note records the account and remains unreviewed.

## Access and storage

FastAPI serves the compiled React client on loopback. Each operation checks the session owner. Passwords use salted scrypt and random session tokens expire after eight hours. Sign out to revoke a session. Use a single server process with one queued research worker. Workspace state, uploads and per-case feedback are under data/Case Runs/workspace. LangGraph uses its existing checkpoint location. Back up both while stopped.

Local files are unencrypted. OS users with filesystem access can read them. Use disk encryption and restricted file permissions. Do not expose the local server publicly. Shared deployment would need TLS, managed identity, throttling, upload scanning, retention controls and a durable job queue.

## Tests

Run `python -m pytest -q` from the root. In web, run `npx playwright install chromium` and `npm test` after building. Set BROWSER_CHANNEL=chrome to use installed Chrome. Browser tests launch an isolated server on port 8766 with synthetic records, a scripted research engine and temporary storage. They never invoke Anthropic.
