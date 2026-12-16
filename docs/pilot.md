# Private lawyer trial

One invited tester on a temporary HTTPS address. No installation on the lawyer’s laptop. The host runs the existing React client, FastAPI workspace, local library, trained models and LangGraph agents on Windows. This is a controlled research trial. The firm CRM is separate.

## Host instructions

1. Use the trusted Windows profile where Daftar already works. Keep the laptop powered, online and awake. Double-click **Start private trial.cmd**. This opens the owner’s controls. Never share the window, a screenshot of the controls, the project folder or the .env file.
2. Select a temporary relay. The provider terminates HTTPS and can see traffic. Use only fictional or thoroughly anonymised examples. The browser needs the exact HTTPS address shown. Do not publish it, forward ports on the router or tunnel the regular local app.
3. Send the link and the username **lawyer** to your friend. Use a separate trusted channel to share the generated password. Each launch replaces the address and password. The sign-in page is publicly reachable while the link is active. Registration is disabled.
4. Have your friend read the six digits shown **in their browser** to you in a phone call. Check their identity and enter the digits in the host window. Click **Approve this browser**. Decline unexpected requests. If you suspect a leak, stop and restart. Never send an approval code from an unsolicited message.
5. Keep the panel open while they test. One browser at a time. The approval number expires after five minutes, the approved session after two hours and the host panel after eight hours. Free links can expire earlier. Sign out before switching devices. An interrupted or inaccessible session can be reset by restarting the panel.
6. **Revoke access and stop** closes the tunnel and stops the pilot. Closing the host window has the same effect. An already accepted provider call may still be charged. Sign-out alone ends the browser session and does not cancel an active job. A new launch can resume the same reviewer's saved files. Never share the same trial profile with a different person.

## Instructions for the reviewer

- Use an invented case or a thoroughly anonymised copy. Remove names, identifiers, signatures, addresses, distinctive facts, filenames, comments and document metadata. Opaque rectangles on a PDF may leave the underlying text intact. Do not upload identifiable, privileged or confidential records.
- Choose **New case**, a short name and jurisdiction. Under **Documents**, add all files first. Use simple PDFs, DOCX, UTF-8 TXT or Markdown, JPEG or PNG. Each file has a 20 MB limit. A case accepts up to ten files and 50 MB total. PDF intake allows up to 80 pages per file. Avoid handwriting and check English OCR against the original.
- In **Research**, state the facts, goal and procedural stage. For example, “Compare these two accounts of the payment. Which facts are disputed? Which documents are missing? Identify relevant authorities and contrary decisions.”
- The first message locks the document set and jurisdiction. Provide clarifications in the same conversation. Add or correct facts in text, ask another research question or request a redraft. A different set of attachments requires a new case. Long research can take several minutes. Reopen the case after a connection interruption before deciding whether to retry.
- Inspect **Authorities** and **Reports**. Check each quotation, applicability, amendments and missing authorities independently. File a correction under **Lawyer feedback** with the original paragraph or authority identifier. This exercise is for evaluation only.

## Pilot boundaries

- The app binds an exclusive random loopback port. The relay is a child process with no Anthropic environment variables. Only the assigned hostname is accepted. The pilot requires exact HTTPS origin and a custom header on writes. A Secure, HttpOnly, SameSite Strict host cookie identifies the requesting browser. The owner approves in the local Windows panel. No remote approval route exists.
- The reviewer has a single isolated workspace in **%LOCALAPPDATA%\DaftarPilot\reviewer**. It includes documents, transcripts, reports, feedback, a separate LangGraph checkpoint database and a daily meter. The regular workspace and its sessions are separate. The public library and trained model files are shared read inputs. No automatic training or CRM import.
- The host and anyone with sufficient filesystem access can read saved data. The pilot does not add file encryption. Keep the profile private and disk encrypted. Stopping, signing out and archiving leave files intact. Agree a deletion date, stop the pilot, and remove the reviewer workspace and any exports or backups under the agreed retention policy. Preserve the meter across restarts within a trial.
- Intake checks authentication before multipart parsing, request size, duplicate names, file format and basic size or expansion limits. Microsoft Defender scans a temporary file before acceptance. Errors block intake. Scanning and format checks do not guarantee safe content or reliable extraction. Accept trusted material only.
- Anthropic receives research inputs. The browser gets no provider credential. Provider charges accrue to the host. Daily limits in Pakistan time are three cases, five starts or retries, 15 replies including clarifications, 30 intake attempts and one active job. A reply can trigger substantial new work. Rate limits also apply to polling and sign-in attempts. Review the panel for call counts and estimated spend.
- The trial uses a USD 10 daily application ceiling for the reviewed Claude Opus 5.5 configuration. Before each hosted invocation the meter reserves one million input tokens at USD 5 per million and up to 32,000 output tokens at USD 20 per million. Calls are serialized and SDK retries disabled. After valid usage is reported, unused funds are released. All input is priced at the higher five-minute cache-write rate. Ambiguous failures retain the reservation. This can pause research well before USD 10 is actually billed. A paused case can be retried after midnight. Prices, token accounting, other apps, taxes and providers are outside this local estimate. Check the [provider tariff](https://platform.claude.com/docs/en/about-claude/pricing) and use a separate restricted provider key and account-side limits where available.

## Host setup and verification

Use the [standard Daftar setup](workspace.md) on Windows with Python 3.11, Tk, Windows Defender, Tesseract, the trained inference bundles, the canonical legal library and the local web build. Keep the current provider configuration in the ignored .env file. Each active agent must use anthropic:claude-opus-5-5 under the standard tariff. Do not enable external tracing or provider overrides. Run the host from this checkout. It does not need the usual server running.

- **localhost.run** uses Windows OpenSSH and a short-lived HTTPS address. The host pins the [published Ed25519 key](https://localhost.run/docs/security) and disables user keys and the SSH agent. The [free relay](https://localhost.run/docs/free-tier) can throttle or rotate domains. Keep files small. Always open the exact HTTPS link. The relay terminates TLS and some nodes omit proxy headers. The web client redirects plain HTTP before rendering the sign-in form. On rotation, close and restart. A temporary link is unsuitable for unattended production hosting.
- **Cloudflare** uses a pinned [cloudflared Windows x64 release](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.0). Put cloudflared-windows-amd64.exe in %LOCALAPPDATA%\DaftarPilot\bin as cloudflared-2026.12.0.exe. The launcher checks the SHA-256 digest in legal_ai/pilot_host.py. This launcher expects no existing default tunnel configuration. [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) require no domain. For optional email verification set DAFTAR_PILOT_EMAIL to one exact address in .env and restart. This disables the alternative provider. Email mode requires the invited reviewer to complete the provider challenge, so the automatic end-to-end link probe is skipped in that mode.
- Both providers keep the server on loopback. In standard mode, the panel displays the link only after an external HTTPS request returns the unique instance marker. If DNS, the provider or the relay fails, restart and choose the other provider. Never disable certificate checking. Do not share a stale URL. The browser must allow first-party cookies.
- When the host is busy, the first visit may take minutes and full analysis can take much longer. Prefer a short text file for the first exercise. Reload if progress stalls. Check the host panel before retrying. Retries may repeat a paid call.

Run the following checks from the repository root. The final command alone opens an external test tunnel. It uses a disposable workspace, a fictional upload, a real browser and Defender, and a scripted research engine. The private approval number travels over the test process's local input pipe. No lawyer credentials or AI key go into test output.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix web run build
$env:BROWSER_CHANNEL = "chrome"
$env:DAFTAR_TEST_PORT = "18976"
npm --prefix web test
node tools/check_private_trial.cjs --live --ssh
```

Omit --ssh to exercise Cloudflare without email filtering. An approved test still needs separate legal review and a browser check from the actual reviewer’s network.
