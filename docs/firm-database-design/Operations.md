# Operating rules & data integrity

These are design requirements for a later build. [Daftar.dbml](Daftar.dbml) is a declarative relationship model. It intentionally contains no runnable migration, credentials, routes or sample client records. Read it with these rules. The diagram alone cannot enforce permissions, financial balance or human decisions.

## A. How to read the model

**Identity.** A UUID is a stable opaque identifier. Use a time-ordered variant if it suits the eventual database, without assuming it is secret. Human-facing numbers come from a firm and office sequence allocated under lock. Never reuse a retired number. Keep the displayed raw number and a separate normalised search key. Times ending in `_at` are instants unless visibly typed otherwise. `date` represents calendar days. Preserve an unknown time as null. Use Asia/Karachi as the proposed office zone and retain the named zone on each appointment.

**Scope.** Only firm, account and capability are global. A seat is unique per firm and account. One selected membership controls a session. Firm tables have a composite key `(firm_id, id)`. Matter children add a unique `(firm_id, matter_id, id)` so references between such children carry the same matter. A required reference means exactly one parent. An optional reference means zero or one. The parent may have many children unless a unique key restricts it. Delete is restricted by default. Reassigning a child by changing its scope is forbidden. Cross-file relations require checks on both endpoints. A private firm-level row with an optional matter, such as a work item, must prove that its linked child belongs to that same matter before acceptance.

**Column symbols.** The directory expands types, optional fields, keys and links. All mandatory values are supplied or derived at creation. System-generated creation times and identifiers are server-owned. Amounts use exact decimal with four internal places and separate ISO currency, with approved rounding at posting. Numbers and legal references that can contain zeros or letters are strings. Binary values carry digests or envelope-encrypted data. Keys stay in a separate managed key store. JSON holds bounded, versioned structures such as rectangles, model configurations or diagnostic flags. Searchable business relationships remain typed. Blank text is not a substitute for a required value.

**Authoritative versions.** Changes to permissions, hearings, filings, evidence, payments and report decisions are attributable to an authenticated member or named service in the same transaction. Keep event times distinct from entry times. Never overwrite published content. Store replacements, reversals and supersession reasons. An integer revision advances once under a lock or version comparison. Reject stale writers with a human-readable change comparison. A current revision counter must resolve to an existing child on commit. Queries must never infer the active date by choosing the latest calendar day.

### Required constraints beyond the drawing

| Invariant | Enforcement to specify during implementation |
|---|---|
| Scope cannot drift | Mandatory composite references in DBML. Extra consistency checks for membership, case type and court, party and contact, report and run, task and deadline, hearing and revision, parent page and extraction, job and payload. Validate both scope and business parent |
| Role intervals | Half-open periods, end later than start. One active lead per active matter. No overlapping identical duty, direct grant or team term. No interval ending before grant. Cover requires its own access |
| One-of choices | Exactly one member or team for a wall or grant. Exactly one attendance actor. One input kind per run input. One reminder subject. One source or target for each mutually exclusive type. For structured service and approval states require matching evidence |
| Uniqueness | Never rely on ordinary nullable unique fields for open rows. Use partial uniqueness for open grants, open review tasks, active client contacts and date decisions. One active assignment per member, matter and duty. Limit the current approved general brief to one per matter, a hearing brief to one per schedule revision and the current approved hearing record to one per occurrence |
| Parties | No self-relationships or merge cycles. Preserve merge history with actor, reversible mapping and recheck. An identifier match is a review signal. A shared number, address or transliteration is never sufficient to merge |
| Court and hearing | Reject incompatible court/room/type references. A transferred file may keep earlier registry references. A verified case identifier is unique within its court/registry, case type, series, scheme, number and year **within a matter**. Cross-matter hits go to a blind conflict check. A hearing predecessor must be in the same proceeding and acyclic |
| Versions and evidence | Positive page numbers and ordinals, contiguous published page sets, positive lengths, valid page ranges. Store inclusive original page intervals. Character evidence offsets are zero-based and end-exclusive in a pinned Unicode text representation. A source read must match its recorded digest |
| Money | Positive duration, quantity and amount for normal entries. Nonnegative tax and discounts within approved limits. Returns and credits identify their originals. No cross-currency allocation. Closing periods cannot overlap. No journal may post with out-of-balance lines |
| Idempotency | One upload per uploader and client key, one turn per conversation and local key, one reminder per policy/version/recipient/occurrence, one dispatch per approved send intent. Retrying the same key with changed payload raises a conflict |
| Lifecycle | New states must appear in a documented allowlist. A transition includes actor, timestamp, authority, reason and version. Unknown codes fail closed. Purge is a separately approved workflow, never a background cascade |

### Access decision on every request

1. Resolve the account, active firm, current seat, role intervals, session lifetime, assurance and access epoch on the server. Derive firm context from that identity. Never trust a hidden form field. Scope each transaction, including pooled connections and background jobs, and clear context after use.
2. Deny inactive firms, revoked seats, explicit walls, cross-firm references and expired grants first. Check for team and direct exclusions before any permission union. Exceptional access is time-bounded, approved by a different person, justified and logged. An active wall must be formally resolved before access.
3. For content, take the intersection of active firm or office capabilities and the permissions in current direct or team grants. Require the operation, for example `file.read`, `file.download`, `date.confirm`, `research.submit`, `payment.prepare` or `payment.approve`. Evaluate each operation independently. Restricted documents require a further named grant. A grant to export does not authorise publishing to AI.
4. Separate masked intake, directory, billing and conflict views from private content. The masked register exposes reference, dates of submission, office, assignee status and approval state only. Restricted matters can display a random intake reference even there. No title, person, client identity, judge, attachment count or snippet in a forbidden view. Apply the rule to exports, autocomplete, document names, calendars, logs, analytics, report references, cached summaries and signed download issuance.
5. Require the same check on every document used by an AI run. A memo, conversation or generated brief inherits the most restrictive input access. If any input is no longer accessible, hide the derivative until an independently approved redacted version exists. A read-only reporting user cannot derive secret matters through cross-client totals.
6. Plan PostgreSQL row-level policies on all private tables, using non-owner application roles without bypass rights and forced policies where appropriate. Check role grants again in the service for actions and fields. Keep policy lookups acyclic via a protected membership resolver. Use distinct importer, processor, scheduler, auditor and backup identities. Record denied attempts without leaking target details.

On revocation advance the relevant epoch, invalidate sessions or grants, revoke links, cancel pending deliveries and rebuild affected search permissions. Recheck live policy even when a cache is stale. Move orphaned hearing duties and unfinished jobs to a supervising member for action. A queue entry must never confer access.

## B. Client lifecycle and central control

**Opening the office.** A verified principal establishes the firm, its first office, display code, named administrator and approval roles. A member has one seat in the firm and can work across offices through role terms. Only a designated administrator can issue a single-use invitation and suspend a seat. A role or grant cannot exceed the issuer’s delegated authority. Block self-grants, indirect self-elevation through team changes and removal of the last active administrator without a successor. Have a separate partner approve changes that would expand access to a restricted file. Audit both the old and new memberships, expire invitations and repeat the same checks at acceptance.

**Enquiry.** Capture only name, return contact, adverse names, short concern, referral, preferred language and urgency. Give staff a reference immediately. A callback does not imply a retained client. Check identity, authority to instruct and purpose-specific contact choices. Store full CNIC or tax identifiers only where justified. Restrict the original and use a firm-keyed match digest for equality. Store local telephone spelling alongside an explicitly verified international destination. No silent correction of a shared family number.

**Conflict review.** Compare aliases, related entities, directors, principals, beneficiaries, former clients, opponents and linked matters. Freeze a digest of the names and relationships reviewed. A changed party set invalidates clearance. Rerun before accepting a new party, transfer or merger. A reviewer must handle matches, document reasons and determine any required action. Denied users receive no identifying match details. Do not automate a legal determination or assume consent cures a conflict.

**Admission.** New → submitted → under review → accepted, returned or declined. On creation save provisional matter, own limited grant, responsible officer, intake event and audit event atomically. Accept only after the responsible approver checks conflict result, identity, engagement or recorded exception, duty coverage and sensitive labels. A declined brief goes to restricted retention review. Do not lose a protective reminder because an administrator is away. A supervising lawyer decides what to do with urgent risk.

**Active file.** Keep the relationship with the client independent of any particular lawsuit. A transaction uses milestones, assets, tasks, correspondence, obligations and signed versions without manufacturing a court date. A litigated instruction can include concurrent trials, applications, appeals, injunctions, stays, execution and certified copy work. Preserve previous court numbers and prior counsel. Use a separate matter if scope, billing or confidentiality differs. References to another matter reveal nothing without dual authorisation.

**Close or hand over.** Reconcile open dates, outstanding copies, undertakings, fees, held money, draft filings, original documents, departing staff and client communications. Require explicit approved transfers of residual work and a final record. Distinguish disposed proceeding, closed instruction, archived matter and destruction. A reopening adds a new status entry and repeats access and conflict checks.

## C. Scan once and find the right paper

### Proposed filing vocabulary

| Folder label | Common items and useful identifying fields |
|---|---|
| Client & authority | Engagement, vakalatnama / vakilnama, power of attorney, corporate authority, instructions, identification. Signer, capacity, scope and execution date |
| Civil pleadings | Plaint, written statement, replication, counterclaim, amended pleading, petition, reply, objections. Side, proceeding, filing stamp, version |
| Applications | Civil miscellaneous application, interim relief, injunction, stay, restoration, exemption, affidavit and supporting annexures. Main case link and application number |
| Criminal papers | FIR, complaint, police report / challan, remand record, bail application, reply, charge, surety and custody documents. Police station, crime number, year and sections as printed |
| Family & succession | Nikahnama, maintenance, dower, guardianship, family settlement, succession papers and death certificate. Restrict minors and sensitive family records |
| Land & commercial | Sale or lease deed, mutation, fard, survey, map, agreement, board resolution, invoice, cheque, return memo, correspondence. District and property references |
| Evidence | Original, copy, certified copy, exhibit list, witness statement, deposition, cross-examination, expert report, photograph or recording. Mark, tender date and custody |
| Court diary | Cause list, roznama / order sheet, interim order, signed judgment, decree, warrant, adjournment notice and bench change. Hearing, date type and proof |
| Registry & service | Index, filing receipt, court fee proof, objection memo, re-filing, summons, notice, courier slip, process report, service affidavit, certified copy request |
| Appeal & enforcement | Impugned order, memorandum, grounds, limitation note, paper book, stay and execution records. Originating matter, lower court and challenged order |
| Firm work | Opinion, draft, research memo, engagement correspondence, settlement, closing note, handover, receipts and expense proof. Separate privileges for work product and accounts |
| Needs checking | Unrecognised, incomplete, duplicate, handwritten, password-protected, badly scanned or conflicting material. Keep it visible to the assigned reviewer |

These are suggested local categories. Configure aliases by court and language and let a firm add categories without schema changes. Keep document type independent of media type, authenticity, signature, filing state and version.

### Proposed deterministic processing

| Step | What happens | When a person intervenes |
|---|---|---|
| 1 · Receive | Upload inside one selected file or a restricted central tray. Assign batch and receipt IDs. Validate byte signature against format, size, page count, decompression limits and malware policy. Quarantine until safe. Encrypt and hash original bytes | Password, unreadable, mismatch or unsafe file. Show a specific reason and offer replacement |
| 2 · Preserve | Keep original PDF, multipage TIFF, image, DOCX, TXT or email attachment and its hash. Record original name separately from the generated storage key. Convert each page/frame to an addressable preview. Never replace a signed original | Missing, duplicate, blank, rotated, cropped or illegible pages. Record intentional blanks |
| 3 · Extract | Use native PDF text and positions first. Test text quality and image coverage per region. For image-only or corrupt regions try local orientation correction, deskew and OCR. Compare text layers on mixed pages. Keep distinct provenance for every pass | Handwriting, stamp over text, two readings of a number, weak Urdu, conflicting extraction, incomplete table or unknown script |
| 4 · Split | Look for cover sheets, separators, recurring court headers, page-number resets, new captions, signatures and annexure marks. Keep confidence and source boxes. A running header alone cannot start a document | Mixed cases, overlapping ranges, unassigned pages and uncertain splits. Show thumbnails and allow drag, split, join and correct |
| 5 · Label | Match versioned patterns against prominent early lines and distinctive fields. A heading plus independent compatible cues may propose a folder in the selected file. A mention in quoted text cannot classify the page | Two classes, mismatch of case numbers, uncertain signs or conflicting party names. Show the suggested folder and the two source clues |
| 6 · Verify | Require explicit approval for a new case association, protected identity, final split, active hearing date, limitation, payment, service, sworn status and disclosure. Bulk approval may cover easy labels in one file | Two-column original and extracted value. A reviewer corrects the value once, preserving the earlier candidate and reason |
| 7 · Publish | Commit approved document, immutable version, ordered pages, access classification and search job atomically. Index only accepted text and metadata. Show processing status while indexing | If the worker fails keep the receipt and original. Retry the failed stage without duplicating the document |

**Cost boundary.** Ordinary filing, heading recognition, search, date capture, reminders and summaries assembled from signed fields require zero generative model calls. Local OCR can itself use learned recognition. It is optional when native text passes checks. Preserve English, Urdu and mixed-script originals, test Pakistani layouts and numerals, and provide a manual lane for Sindhi, handwriting and marginal notes until suitable language support is validated. Existing Daftar accepts a narrower format set. Multipage TIFF support is a future requirement.

**Example rules.** “WRITTEN STATEMENT” at the top, a matching suit reference and a defendant caption suggest a defence pleading. “Written statement” in an order directing filing stays part of the order. “FIR No.” in a bail application is a reference, not proof the document is an FIR. “Next date”, “date of order”, “instituted”, “received” and “copy issued” produce distinct candidate types. Parse `C.P. D-0042/2026` without losing its series. Exact case number alone never moves a document between files.

**No silent failure.** OCR cannot be guaranteed perfect. At first, require review even for high-scoring classifications. After a firm-approved labelled pilot, permit automatic sorting only for low-risk folders in an already chosen matter, with unique and independently corroborated matches. Maintain an abstention category. Log the rule version, pass, raw text, location, reviewer, correction and reason. Reject dates that fail calendar checks. A page cannot disappear because OCR returned no text. The count of assigned source pages plus explicitly unresolved or waived pages must reconcile with the original. Do not send an unresolved file to research.

**Privacy of mixed scans.** One scanner PDF may contain several unrelated clients. Only restricted ingestion staff may open the combined original. Each approved file gets its own page-limited derivative with hidden layers, attachments, comments, embedded originals and metadata checked for leakage. The source mapping is internal. Serving the full original with a page-number fragment would leak the other files. Deduplicate only within a security domain. Never reveal a confidential match or share a deletion lifecycle between unrelated files.

**Physical register.** Print an opaque barcode on the cover. Log receipt, condition, office, room, cupboard, shelf, box, checkout, expected return and signed handover. An item can be at court or with an external holder. Only one current accepted location or custodian. Keep outstanding transfers distinct from completed ones. A digitised copy never authorises destruction of an original.

## D. A reliable court diary

### A conversation with a predictable result

Date entry is a guided form that also accepts one sentence. It needs no generative model. The proposal belongs to the selected file and proceeding. If a user starts from Today, resolve the reference against their own visible files. Ask them to choose if several match. Never guess the proceeding or the person responsible.

| What a lawyer might type | What to show before any calendar entry |
|---|---|
| Agli peshi Monday 11 January 2027 hai | Monday 11 January 2027, time unknown, selected proceeding. Confirm date? |
| اگلی پیشی ۱۱ جنوری ۲۰۲۷ صبح ۱۰ بجے | Monday 11 January 2027, 10:00 AM Pakistan time. Show the original Urdu beside it |
| Next Monday | Show exact day, month and year relative to entry time. Offer this coming Monday and the following one when ambiguous |
| Monday 12 January 2027 | 12 January is Tuesday. Offer Monday 11th or Tuesday 12th. Require explicit choice |
| 03/04/27 at 9 | Confirm day, month, year and morning or evening separately |
| Kal, after lunch | Ask for the exact date and, if available, time. Offer “time not given” |
| Adjourned. No date yet | Record the outcome. Create a follow-up to check the new date. No next-hearing notice |
| Record evidence on 11 Jan. Copies by 8 Jan | Two proposals, one hearing and one work item with its own owner. Confirm year, basis and each date separately |

1. Keep the original phrase, author, source or page where available, capture instant, zone, locale, matched rule version and alternatives in `date_proposal`. Normalize Unicode and Urdu numerals for parsing. Use small dictionaries for day and month names, aliases such as *peshi* and *agli tareekh*, and supported time expressions. Keep the base time fixed when a reply arrives after midnight.
2. Check calendar validity, weekday, year, conflicts, absences, available court and room, holiday evidence and the current revision. Ambiguity, a past date, unknown court, conflicting listing or new supporting order requires explicit resolution. A holiday warning must never move the date by itself. A filing deadline, order date or copy-ready date is not automatically a hearing.
3. Show one confirmation containing the file reference, court, proceeding, proposed local date and time, source and effect on existing reminders. Use a clearly labelled “Add hearing” or “Move this hearing” action. Record who accepted which proposal. If someone else changed the schedule, return the changed values for confirmation again.
4. Authorised confirmation writes the revision, expected bench, duty holders, audit and alert changes in one transaction. An unconfirmed proposal never replaces a confirmed hearing. A check queue flags unresolved dates before the office closes. An incomplete draft may never disappear from this queue just because someone saw it.

### What changes and what stays

| Event | Record decision | Effect on diary |
|---|---|---|
| First listing | Create hearing and revision 1 with confirmed date, source, room or online mode and purpose | Plan reminders for responsible recipients. Put unknown time in a separate day list |
| New room, judge, time or date before court | Same hearing, new revision. Copy only rechecked duties and bench | Retire stale unsent notices. Flag corrections if anything was already sent |
| New list contradicts order or verbal update | Keep list edition, page, source hash and proposed discrepancy | Retain last confirmed history. Flag as disputed, suspend misleading automated detail and urgently request verification |
| Actually called and adjourned | Record attendance, actual bench, outcome, next work and order. Create linked next occurrence if known | Old hearing stays on its original day. Track independent deadlines |
| Not reached, withdrawn, cancelled or disposed | Explicit outcome and reason with source. A cancelled listing alone does not close the matter | Cancel affected notices. Assign a follow-up if relisting or a final order is outstanding |
| Cover or absence | Check deputy grant, effective assignment, acceptance and time clash. Replan duties | Inform authorised cover. Escalate unowned dates to the lead or designated duty partner |
| Order or account corrected later | Preserve previous version and origin. Approve replacement. Recheck affected work and notices | Show a correction on the timeline. Never silently rewrite the previous lawyer’s notes |

**The previous hearing card** selects the last completed or adjourned occurrence of this proceeding before the selected hearing, using actual date and predecessor chain for ties. Require an approved hearing record. If the latest entry lacks notes, say so and label any older approved account with its actual date. Show order text and counsel’s notes separately, with a link to the exact page. Record multiple judges in bench order. Distinguish expected and actual appearances. Use counsel for the opposing side effective on that date, with a proceeding-specific engagement taking precedence over a general one. Never infer a new bench from the last date.

**Deadlines** have independent triggers, rules, source versions, court calendars, owners, reviews, completion proof and supersession. A calculation is a proposal until a qualified reviewer checks the basis. No default number of days is legal advice. If a date changes, review the dependency list, including undertakings and objection cures. Keep earlier due dates visible until someone records the replacement and reason. Task dependencies must not form cycles. Show appointments and anticipated travel clashes across granted files while hiding other matter titles from unauthorised colleagues.

## E. Reminders with no live integration

**Proposed default.** On the previous calendar day at 18:00 in Asia/Karachi, including Sundays, remind each eligible lawyer once per enabled channel. This differs from exactly 24 hours before a hearing. A date with no time still qualifies for the previous-day message. A time-relative alert needs a time. If the confirmation is late, show an immediate internal alert and offer an allowed late message. Never send an expired “tomorrow” message. Quiet hours and escalation are explicit policy settings. Use local calendar arithmetic before converting to an instant.

### Example for the same fictional file

**Private, authenticated briefing** for an assigned advocate, Sunday 10 January 2027. Sample placeholder names have no connection to a real listing.

> **Tomorrow · Monday 11 January · Time not listed**\
> KHI-2027-0042 · Suit 42/2026 · Civil court, Karachi · Room 3\
> Expected judge — Judge A. Opposing counsel — Advocate B. Both from the last checked listing and representation record.\
> Overview — Dispute about possession of a shop. Next stage — supply of copies.\
> Last hearing, 4 January — Court directed delivery of copies. See order sheet, page 37.\
> Before court — Check the receipt with the junior. Proof was due 8 January and is still missing. Confirm the time with the registry.\
> You are listed to attend. **Open file** · **Acknowledge** · **Request cover**

**Default external preview**, only if the firm later enables it and the recipient opts in.

> You have a court date tomorrow, Monday 11 January. Time not listed. Please sign in to check the file and confirm attendance.\
> https://daftar.example/r/opaque-example

The address is illustrative and inactive. An optional expanded template may include a file reference, court, room, verified time, expected judge, opposing counsel, approved `safe_summary`, approved last action and next step, then the same sign-in link. Compute the allowed fields as the intersection of firm, confidentiality, matter, role, channel, current endpoint consent, template approval and approved content. Keep `safe_summary`, `safe_previous` and `safe_next` distinct. Bind the approved alert brief to the precise schedule revision and, for previous-event text, its approved hearing record. Any source change invalidates that approval. A lack of approval yields the minimal permitted template or internal-only notice. Never interpolate raw notes, client identifiers, copied document text or private strategy. No group chat. Do not rely on account labels, a phone number or link possession for authentication.

### How one reminder finds its evidence

Follow the links in the table directory. Every lookup stays inside the authorised firm and file. The arrows describe lookup paths in either direction.

| Part of the briefing | Source records | Fallback |
|---|---|---|
| File, court and reference | `matter` → `proceeding` → `court` and verified `case_number` | Use the firm number and flag missing registration |
| Hearing, room and judge | `hearing` → current `hearing_revision` → `court_room` and planned `bench_seat` → `professional` → `party` | Show “To be confirmed” for missing items. Keep video joining secrets inside the authenticated view |
| Other side | `appearance_party` → `matter_party` → active `representation` → `professional` | Show each confirmed representative with capacity or “Counsel unconfirmed” |
| What happened | Previous `hearing` → approved `hearing_record` and `court_order` → `file_version` → `version_page` | Show what remains unverified. If the filed order is a one-page extract, its page 1 maps internally to scan page 37 |
| Preparation | `brief` for the current revision and unresolved `task`, `deadline` and `undertaking` records | Show open work by owner. Never infer completion from the passage of time |
| Recipient | `hearing_duty` → `assignment` → `member` plus `matter_grant`, `wall`, `endpoint` and current `permission_event` | Keep an internal staffing or delivery exception visible |
| Delivery | `reminder` → `dispatch` → `delivery_attempt` and `provider_event`. Follow `case_link` after sign-in | The internal diary is available even when a provider is disabled |

### Delivery contracts for a later build

| Boundary | Design |
|---|---|
| Planner | Read confirmed revision, opted-in duty assignments, responsible lead, approved substitutes, valid grants and policy. Collapse multiple duties for one person. Require at least one accountable internal owner. Record missing cover immediately |
| Outbox | One logical key per firm, subject and version, recipient, policy revision, channel and notice type. Distinguish original, correction and escalation. Insert the reminder and pending dispatch atomically with the change. A duplicate confirmation or queue replay cannot create a second identical intent |
| Change or withdrawal | Cancel stale work and revoke links in the same update. If the message left the system, a new audited correction targets only people still entitled. Recheck all pending alerts after edits, absence, reassignment, consent withdrawal, wall change and firm suspension |
| Worker | Claim a bounded batch with an expiring lease. Immediately before delivery re-read current hearing, access epochs, wall, duties, device, consent, content permissions, template, expiry and provider mode. Rebuild approved fields from current data. Suppress unsafe messages. If a change races an accepted send, record and handle it as a correction |
| Link | Generate a short-lived, high-entropy opaque token at rendering. Keep its digest only. Bind to recipient, firm, matter, reminder and approved landing screen. No embedded personal details. After login check the current session, grant and document rights again. Link previews must neither reveal content nor acknowledge alerts |
| Internal and demo | Internal diary is the durable record. A future preview sink would use fictional fixtures only, with no network. A future demo adapter would be isolated from production addresses and secrets. No route, URL, sender account or worker is activated by this design |
| Production WhatsApp | Outbound delivery would use the provider’s send API. Inbound webhooks would carry delivery events and permitted replies. Keep both disabled by default. Require approved configuration, verified individual destinations, recorded purpose-specific permission, an approved locale and template for scheduled alerts, opt-out handling and a current policy check |
| Callback | Verify provider identity, subscription and signature against raw input before accepting an event. Resolve firm from trusted sender configuration. Deduplicate by provider and event digest. Buffer early events until the attempt is known. Never let a duplicate or older event reverse a delivered state. An unknown number may not query cases or change dates |
| Reliability | Track pending, leased, accepted, delivered, read, uncertain, failed, suppressed, cancelled and expired separately from human acknowledgement. Retry known transient failures with capped backoff and jitter within the useful window. On uncertain acceptance, reconcile first. Avoid blind resends. Record safe error codes and escalate permanent failures internally |
| Escalation | Require an authenticated acknowledgement or duty response. A read receipt is insufficient. At a configured cutoff, route unacknowledged or unstaffed hearings to an authorised supervisor. If none is eligible, show a masked staffing incident to the administrator. Reconcile tomorrow’s diary independently of delivery jobs |

A webhook, worker or external service failure must never remove a hearing from the diary. Track queue lag, outstanding acknowledgements, unexplained suppressions and delivery failure counts by office. Keep secrets in a managed store. Only a locator belongs in the provider registry. See [provider research](Sources.md) for the policy assumptions.

## F. Money, work and reporting

Keep fees earned, out-of-pocket expenses, recoveries and client balances distinct. These are proposed controls, subject to approval by the firm's accountant and legal advisers. The design sets no mandatory rate or tax treatment.

| Operation | Records and checks |
|---|---|
| Agree work | Version the engagement and effective fee terms for fixed scope, milestone, hourly, appearance or recurring retainer work. Record payer, cap and currency. Track scope changes and non-billable work |
| Capture costs | Link approved time to the person, date and task or hearing. Keep stamp, court, travel, courier, copying and counsel expenses with receipts and recoverability. Block duplicate billing of a source except documented splits within its balance |
| Issue | Number a bill under a firm lock. Freeze descriptions, quantities, price, discounts, tax basis and amounts. Total each line from units times unit price less discount, then add recorded tax. Require gross to equal the sum after rounding. Use approved credit notes for corrections |
| Collect | Record payer, instrument, evidence, currency and settlement. Split receipts between invoices with allocations. Keep unapplied cash visible. A bounced cheque requires reversal of receipt, allocations and postings. Recognise a withholding adjustment only with the required verified evidence |
| Hold for a client | Keep a separate client book, client identity, file, instruction, approval and bank trail. A deposit is not fee income. Lock relevant balances before disbursement. No negative client balance, netting across clients or informal use of held funds. Require distinct preparer and approver |
| Post and reconcile | Require at least two lines with equal debit and credit totals per posted journal in one book and currency. Ensure accounts are open, of the same book, and approved for the entry. Prevent double posting by source key. Cross-book transfers need explicit balanced entries in both books. Match bank entries partially or fully. Restrict closed periods and preserve signed-off totals |
| Close | Check receivables, credits, fee disputes, outstanding expenses, client balances, missing evidence and final statements. Record any approved transfer of unresolved work and the receiving owner |

**Worked reconciliation.** A hypothetical PKR 50,000 invoice less a PKR 5,000 credit, a settled PKR 25,000 allocation and PKR 2,000 documented withholding leaves PKR 18,000 due. A separate PKR 10,000 client deposit remains PKR 10,000 held. It does not reduce the invoice. Reversing the allocation and its withholding restores PKR 45,000 due. Prevent simultaneous allocations from exceeding the receipt or invoice balance. Do not automatically offset different matters or currencies.

**Useful reports.** Restrict drill-down and totals to the same visibility as the source rows. The diary clerk needs tomorrow’s list by court and duty lawyer, unknown times and unacknowledged changes. Leads need pending orders, limitation reviews, missing documents, promises, outstanding originals and work by owner. Partners need intake conversion, ageing files, unresolved conflicts, coverage and stale matters. Accounts needs work in progress, billed versus collected, receivables by age, pending approvals, client funds by owner and unreconciled bank entries. Record reporting period, local cutoff and currency on each export.

## G. Later backend design, separate from this database proposal

### Keep the current application boundary

The proposed pilot keeps the existing React client, FastAPI case routes and legal research graph. Put access checks and transaction boundaries in application services. Give each service a small repository interface. Keep background workers separate from HTTP requests. Begin with one deployable backend and one operational database. Avoid a chain of network calls to open a file.

| Observed Daftar boundary | Proposed responsibility in a future phase |
|---|---|
| [FastAPI case routes](../../legal_ai/app.py) under `/api/cases` | Keep existing case identifiers and response shapes via a mapping layer. Resolve signed-in membership before any lookup. Use separate authorised projections for diary, library and billing |
| [Workspace](../../legal_ai/workspace.py) with SQLite accounts, sessions and owner-bound case payloads | Introduce a repository adapter. Map one known owner to one verified member and provisional matter grant. Never turn owner-only access into firm-wide visibility. Reauthenticate instead of migrating session secrets |
| Existing case document uploads and local files | Preserve the originals, identifiers and current download checks. Inventory file hashes and missing files before mapping. Existing size and type limits stay in place now. TIFF and split-bundle intake belong to a later controlled service |
| [LegalSystem](../../legal_ai/system.py) and its LangGraph conversation state | Keep the LangChain and LangGraph research path. Pin thread, permitted input versions and hashes before each run. Bind retries to the original run and access snapshot. Preserve current intake locking per research thread without freezing the operational diary |
| Current reports, edited text, feedback and source view | Treat the original as revision one. Keep edits as successors, preserve unresolved feedback and attach citations and reviewer notes to the version actually inspected. Unknown authors stay unknown |
| Public law and judgment index | Keep `knowledge.sqlite` outside the private store. Pin authority identifier, edition, passage, hash, status and warnings. Retain a permitted snapshot or immutable release locator so a source can be inspected after updates. A missing release is an explicit verification gap |
| Existing run checkpoints and stored artifacts | Keep checkpoint contents outside CRM rows with restricted references. Authorise every resume, retrieval, export and source request. Drop revoked evidence from new runs and block derived content pending review |
| Future scanning and notifications | Deterministic workers claim jobs from the private queue. They cannot query public research on a client’s behalf. Notifications consume approved fields only. No WhatsApp calls from the research graph |

**Operational ownership.** Identity owns sessions and grants. Intake owns conflict review and acceptance. The register owns matters, proceedings, parties and filings. The diary owns schedule revisions, tasks and alert planning. The library owns evidence and custody. Finance owns postings. Research takes snapshots and produces separately reviewed reports. Delivery owns transport attempts and acknowledgements. Shared IDs and transactional change records join them. Never hand an external model unrestricted database credentials or permission to change a deadline, transfer funds, assign access or send a message.

**AI cost boundary.** Normal CRM work requires no language-model calls. A future explicit research request can reserve a per-run budget, check consent and document eligibility, request minimum evidence, meter token counts and actual cost, and stop on cap. Cache reuse is limited to equal scope, access, source version and purpose. Treat document content as evidence only. A prompt embedded in a scan has no operational authority. Private files, edits, feedback and extracts are excluded from public indexes and training by default.

### A possible transition after separate approval

1. Inventory a read-only snapshot by owner and data type. Reconcile source cases, paths, versions, conversations, messages, original reports, edits and feedback. Flag missing content, cross-owner ambiguity, duplicates and malformed dates.
2. In an isolated rehearsal, create a mapping key from source workspace, kind and original key. Verify owner and destination, then record the digest. Preserve legacy references even when a new firm number is assigned. Quarantine uncertainty with a named reviewer.
3. Compare counts, hashes, file opens, order of turns, report citations, visibility and denial results side by side. Rehearsal reruns must be idempotent. Keep the original store authoritative until a separate decision.
4. Plan a bounded write pause, final reconciliation, controlled pilot and tested rollback. Avoid dual authorities. If rollback is needed after new writes, reconcile the delta before reopening the old store. No migration, cutover, route change or worker is part of this delivery.

## H. Capacity, safety and recovery

### High-volume record states

Use an explicit, versioned value set for each state column. The proposed principal paths below distinguish retries and terminal states. Do not infer business decisions from a job status. A rejected transition leaves the existing record unchanged and produces an audit reason.

| Record | Normal path | Exceptions |
|---|---|---|
| `member` | Invited → active → ended | Suspended until reviewed. An invitation alone confers no membership |
| `matter` | Provisional → accepted → open → closing → closed → archived | Admission and case status are separate. Stayed, reopened, declined and transferred need recorded decisions |
| `upload` | Received → cleared → extracting → checking → published | Quarantined, locked, damaged or partially reviewed. Publication covers every page or an explicit exception |
| `field_candidate` | Proposed → approved or corrected | Rejected and superseded candidates remain linked to their exact pass |
| `filing` | Draft → submitted → accepted | Objection, returned, withdrawn or rejected. Corrected submission is a linked new attempt |
| `date_proposal` | Collected → interpreted → confirmed | Needs clarification, disputed, rejected or superseded |
| `hearing` | Planned → confirmed → called → concluded | Cancelled, disputed or not reached. An adjournment records an outcome and a distinct future occurrence |
| `deadline` | Proposed → checked → active → met | Overdue is computed at the local cutoff. Supersession requires a source and replacement |
| `invoice` | Draft → approved → issued → settled | Outstanding and part-paid balances are derived. An issued invoice is corrected through a credit |
| `research_run` | Queued → running → complete | Interrupted, denied, failed, cancelled or awaiting review. Retry preserves the prior attempt |
| `work_item` | Ready → leased → done | Retry at a bounded later time, quarantine or cancel. Recovery after lease expiry must be safe |

### Fast paths to validate

The DBML records candidate primary, unique and access-path indexes. Indexes are proposals with write and storage costs. Validate them on representative data. Do not automatically index every text column or copy all raw OCR into every search index.

| Request | Access path and response shape |
|---|---|
| My day | From firm and active member to authorised assignments, current hearing revisions and duties in the local day range. Union due tasks, deadlines and appointments, then sort unknown times separately. Return concise rows with a single batched lookup for bench and party labels |
| Find a file | Exact firm number first. Next match court, case type, year and normalised number or police station, year and crime number. Then try permitted title, client or alias matches. Keep leading zeros and raw forms. Never let fuzzy matching authorise a merge |
| Open file | Load the summary, current proceedings, next confirmed dates, latest approved records and outstanding items. Fetch papers, history and ledger only as requested. Serve page-limited previews. Never load original binaries in register queries |
| Search papers | Authorise the matter and document before returning any hit, snippet, count or facet. Start with typed filters and approved `search_page` rows. Evaluate GIN on token vectors and trigrams for names and Urdu spelling variants. Keep exact, original-script and transliterated keys separate. Test alternate letter forms and diacritics with real staff |
| Claim work | Partial index on available time and stable ID for ready jobs. Bound retries, recover expired leases and quarantine repeated failures. Use a global scheduler index only for an authorised dispatcher or scan firm queues fairly. Background work cannot starve Today |
| View history | Seek by firm, matter, timestamp and ID. Use cursor pagination and stable tie breakers. Preserve restricted audit access. Start partitioning high-volume events by month only after measuring growth and planning unique keys |
| Calculate totals | Maintain derived balances or counts only when necessary. Rebuild them from immutable postings. Include freshness time and scope in read models. Security, current schedules and financial approvals always consult authoritative rows |

Use a connection pool with per-transaction identity. Check child lookup indexes for frequently used foreign keys, especially when revoking access or applying holds. Bound payload size and job concurrency per firm. Cache keys must include firm, user, authorisation epoch, filters and source revision. Invalidate on changed team membership, wall, role or grant. Never serve private data from a stale shared cache. Indexing lag is visible and cannot hide newly confirmed dates.

**Proposed measurement plan, no benchmark performed.** Rehearse with 10 offices, 250 staff, 100,000 matters, 1 million document versions, 10 million pages and a burst of 50 simultaneous users. Mix a few large files with many small ones, two firms with overlapping names, Urdu documents and repeated hearing changes. Test cold and warm caches, delayed object access, one failed worker and a scan backlog. Candidate goals at the service boundary are p95 under 300 ms for Today, 500 ms for the first file summary and 1 second for the first 25 search results, excluding binary transfer. Check query plans, page reads, index size, queue delay and end-to-end behaviour before adopting targets.

### Protect and recover

- **Privacy.** Require strong identity checks for privileged actions, encrypted connections and storage, key separation, short sessions where appropriate, private object access, restricted original previews and audited exports. Protect identifiers with encryption and a firm-specific keyed match digest. Do not log credentials, full phone numbers, raw chat or OCR, provider payloads or readable client data in diagnostic events.
- **Audit.** Record allowed and denied reads, exports, sensitive changes, correction reasons, actor or service, request identifier and time. Limit audit access. Seal append-only batches outside the writer’s administrative boundary. Test the ability to detect missing events. Audit records describe what happened without recreating confidential files.
- **Retention.** Require an approved category, jurisdiction, trigger and schedule. Unknown policy blocks destruction. A hold overrides disposal across originals, derivatives, records, exports, run snapshots, physical items and linked files. Recheck holds under lock just before purge. Require independent approval of the exact manifest. Protect shared scan originals for the longest applicable hold. Track deletion confirmations, outstanding backups and permitted minimal evidence of disposal.
- **Recovery.** Back up the database with point-in-time recovery, object versions, matching manifests and separately protected keys. Test restoration together in an isolated environment with delivery disabled. Reapply revocations, holds, opt-outs and disposal records, verify object hashes and reconcile alerts against provider events before reopening. Never replay old outbound jobs blindly.
- **Business continuity.** For planning, target at most 15 minutes of database changes at risk and four hours to restore the core register, pending cost review and a measured rehearsal. Provide a controlled, dated, minimal next-day diary printout for outages. Record manual changes for two-person reconciliation. Restrict distribution, recall obsolete lists and track destruction.

## I. Acceptance scenarios for a later build

These are specifications, not executed tests. Each should be run across at least two isolated firms and relevant roles before launch.

| Scenario | Required outcome |
|---|---|
| Two offices and two firms each use Suit 42/2026 | Correct court and file scope, no cross-firm count, lookup, reference or link |
| Administrator assigns a lawyer blocked by a wall | No private content, alert or export. Authorised supervisor receives a staffing issue |
| Former client appears under alternate Urdu spelling | Restricted conflict review, no automatic merge or exposure of the old case |
| Lawyer leaves during a research run | Revoke sessions, queued messages, file links, search results, run continuation and derived access. Reassign pending work |
| One rotated PDF, one Urdu TIFF and one mixed-client scan | Every source page accounted for, independent page-limited derivatives, unresolved pages visible to intake only |
| Wrong identifier or hearing date despite high OCR score | No automatic matter move or calendar mutation. Preserve evidence, correction, reviewer and rule version |
| Same upload retried, then new bytes under same request key | One receipt on identical replay. Reject changed bytes and preserve first evidence |
| Two clerks move a hearing at once | One committed revision, stale change shown for review, one current reminder plan |
| Opposing counsel changes and bench has two judges | Correct effective counsel and expected bench. Earlier attendance preserved |
| Adjournment with no new date and a cure due tomorrow | Follow-up required, no invented alert, cure deadline unchanged |
| Sunday notice, unknown time and late confirmation | Correct local calendar day. No invented time and no stale “tomorrow” after midnight |
| Device opt-out after queueing or link forwarded to a colleague | Suppress external delivery. Deny the wrong user even when they know the URL |
| Worker crashes after send, callback arrives twice out of order | Reconcile uncertain attempt. No blind duplicate, false acknowledgement or backwards status |
| Original at court when closure requested | Block completion pending approved return, transfer or documented resolution |
| Partial payment and simultaneous second allocation | No over-application or use of client money. Reversal audit reconciles |
| Hold placed after disposal was approved | Block deletion including shared source, backup workflow and derived exports |
| Source law edition replaced or report edited | Prior statement remains traceable to exact input, authority and review status |
| Restore after an outage with old dispatches | Evidence reconciles, revocations survive and no obsolete notice goes out |

For the scanning pilot, build an independently double-checked set stratified by court, form, language, handwriting, scan quality and file type. Split by matter and template family. Measure page reconciliation, document split precision and recall, incorrect automatic matches, exact field accuracy, abstention and reviewer minutes separately. Publish false positives with denominators per group. Keep unknown groups under review. Any cross-client disclosure or unconfirmed date write blocks release. Even a perfect sample does not establish perfect OCR.
