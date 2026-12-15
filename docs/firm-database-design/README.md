# Daftar · A law firm’s shared case register

**Design for review · 16 December 2026 · Pakistan · No system changes**

A lawyer should be able to open one file and answer five questions in under a minute. Who do we represent? What happened last time? What must happen next? Who is doing it? Where is the document that proves it?

[Open the visual guide and table directory](Guide.html) · [Detailed operating rules](Operations.md) · [Database relationship model](Daftar.dbml) · [Research notes](Sources.md)

## 1. Start with the file a lawyer recognises

Give each instruction a permanent, human-readable **firm file number**, for example `KHI-2027-0042`. Keep it even if a clerk misread a heading, the court renumbers the case, the client changes lawyer or the file goes on appeal. Use an opaque internal ID in links. Treat a firm file as a **matter**. It can be advice, a property transaction, a family dispute, a criminal defence or a bundle of related proceedings.

| A lawyer asks | The register reads | What appears |
|---|---|---|
| What am I doing today? | Current assignment, attendance duty, task, deadline, appointment and absence | My diary, times still unknown, clashes, urgent items and overdue work |
| Which Ahmed file? | Authorised client names, alternate spellings, file number, court, district, FIR and year | A short list with safe distinguishing details. No suggestion from a restricted file |
| Who is on the other side? | Parties and counsel for the selected proceeding on the hearing date | Names, capacities, verified contact routes and when representation changed |
| What did the judge say? | Previous completed hearing, actual bench, approved hearing record and linked order | Separate court directions, lawyer’s account, unresolved points and a page link |
| Which copy did we file? | Filing attempt, ordered bundle, exact signed version, receipt and later objections | Filed copy with stamps, acknowledgement and cure date |
| Who has the original? | Barcode and last accepted custody event | Office, room, cupboard, shelf, box or named custodian and return date |
| How much is outstanding? | Issued bills, credits, settled allocations, tax evidence and client ledger | Fees due and money held for the client shown separately to authorised staff |

### The front desk

Keep five ordinary destinations. Offer English and Urdu labels, support right-to-left layout, retain original spelling, and allow Roman Urdu searches. Let staff type common names for documents and hearings. Show a short label before any technical reference.

| Destination | First screen | Typical action |
|---|---|---|
| Today · آج | Hearings, deadlines, callbacks and changes requiring acknowledgement | Confirm a date or ask for cover |
| Files · مقدمات | My files, team files I may access, recent and archived | Find or open a file |
| Clients · موکل | Enquiries, contact history and authorised people | Register an enquiry or call |
| Add papers · کاغذات | Upload, recently scanned, needs checking, return originals | Photograph or scan a bundle once |
| Accounts · حساب | Fee notes, receipts and expenses for permitted users | Record a payment or print a statement |

Administration is a separate, permission-dependent destination. Research remains inside the matter. A lawyer never needs to know a model name, create an embedding or manage a processing queue. The preferred file view opens on **Next hearing**, **Previous order**, **To do** and **Papers**. Show a separate line for each active proceeding. Do not collapse two upcoming hearings into a single date.

## 2. A worked file from paper to court

All people, events and identifiers in this example are fictional. The calendar dates illustrate behaviour, not an actual court schedule.

1. **Front desk** records a prospective client, two spellings of the name, an opponent and a callback. A conflicts officer checks both names, connected companies, former clients and other parties. A potential conflict is visible to the officer. The receptionist sees only “Review needed.”
2. **Advocate** starts `KHI-2027-0042`, selects Sindh and adds a property dispute. The firm registers it immediately as provisional. The creator has a narrow intake grant. A designated intake reviewer can check it. The rest of the firm sees nothing. Staff may protect an urgent date while acceptance is pending.
3. **Administrator** sees an intake reference, office, creator, status and reviewer. A partner clears the conflict and approves scope. The administrator assigns a lead, junior and clerk with different rights. The file becomes active in the same register. No copy is published to everyone.
4. **Clerk** uploads one 37-page PDF. Proposed contents are a plaint on pages 1–8, a vakalatnama on page 9, annexures on pages 10–36 and an order sheet on page 37. The last date is faint. The clerk checks the split and date against page 37. Until review the date stays provisional. A restricted page never gives access to the original whole bundle.
5. **Hearing diary** records what actually happened on 4 January 2027, the actual judge, appearances and an order to provide copies. The proposed next listing is 11 January. The advocate assigns the copies to a junior, due 8 January. This work remains due even if court adjourns.
6. **Advocate** types “Agli peshi Monday 11 January 2027 hai.” Daftar offers “Monday 11 January 2027 · time not given · Karachi · Suit 42/2026. Save this date?” No time is invented. The lawyer confirms. The diary displays the order sheet and who confirmed it.
7. **Reminder** is due Sunday 10 January at 18:00 Pakistan time under the proposed office policy. The private brief shows the known bench, opposing counsel, last directions, outstanding copies, attendance duty and direct file link. WhatsApp is disabled. A preview is described in the operating rules.
8. **Change of date** arrives on a supplementary list. Show the conflict, keep both sources and alert the responsible lawyer. On confirmation the old reminder is cancelled or followed by a correction. The original hearing history survives.
9. **Closure** requires an approved handover or completion of pending work, return of originals and reconciliation of client money. An archival or disposal hold outlives staff changes.

## 3. The relationships that matter

Read each arrow as a relationship. A person can take different roles in different files. A court number identifies one registration in context. A file can have several of them.

```mermaid
flowchart LR
  Firm --> Seats[Staff and teams]
  Seats --> Rights[Access grants and walls]
  Rights --> File[Private matter]
  Enquiry --> Check[Conflict review]
  Check --> File
  People[Clients and other parties] --> Roles[Party roles]
  Roles --> File
  File --> Track[Proceedings]
  Track --> Dates[Hearings and changes]
  Dates --> Bench[Bench and appearances]
  Dates --> Record[Outcome and directions]
  Record --> Work[Deadlines and tasks]
  Dates --> Notice[Reminder and acknowledgement]
  File --> Papers[Documents and versions]
  Papers --> Evidence[Source pages and originals]
  Papers --> Filing[Filing and service]
  Track --> Filing
  File --> Fees[Fees and client funds]
  File --> Run[Research snapshot]
  Papers --> Run
  Run --> Report[Memo and citations]
```

### Important distinctions

- A **plaint** is a civil pleading. A **plaintiff** is a party. **TIFF** is an image file format, sometimes with several pages. One TIFF can contain many pleadings. The [Lahore High Court civil rules](https://library.lhc.gov.pk/pdf/RulesAndOrders/Volume1.pdf#page=21) illustrate pleading terminology. Court-specific rules still need local verification.
- An **FIR or crime number** is a police reference. A bail application, trial and appeal can each carry another number. A **diary number** may exist before a registration number. Keep leading zeros, hyphens, court, registry, year and original spelling.
- A **cause list** is a listing source. Attendance, an adjournment and the order eventually issued are separate facts. [Islamabad High Court lists](https://mis.ihc.gov.pk/frmCausLst) include several kinds of lists. A record can change even after a first reminder.
- A **client** may be a company. Its director, authorised contact, payer, beneficial owner and witness can be different people. A client-level relationship never grants access to every matter for that client.
- **Public law**, **private client files** and **firm-approved reusable know-how** are distinct. In this design there is no automatic promotion of a private brief into a public corpus, a shared template or training data.

## 4. Who may see what?

Proposed starting roles are editable. Rights are checked on every operation. “Assigned” below means the person also has a current access grant and passes all restrictions.

| Role | Normal scope | What the person can do | Boundary |
|---|---|---|---|
| Firm administrator | Firm roster and masked register | Invite, suspend, assign, route intake and see queue health | No automatic privilege to read pleadings, bypass walls or inspect bank records |
| Managing partner | Approved office or practice portfolio | Approve scope, staffing, closure, controlled exports and exceptional access | No self-approval or wall override |
| Conflicts officer | Protected identity index | Investigate matches, document resolution and initiate restrictions | Return a decision without revealing another file |
| Lead advocate | Granted matters | Approve briefs, hearing records, filings, client contact and research | Sensitive documents still require clearance |
| Junior or associate | Granted matters | Draft, research, propose dates and complete work | No independent publication, client disbursement or broad export by default |
| Clerk or munshi | Intake or named files | Scan, file, collect copies, record service, propose dates and track paper | No private strategy, accounting or AI submission by default |
| Reception | Enquiries and appointment details | Take calls, identify authorised contacts, book meetings | No case merits, classified attachments or conflict details |
| Accounts | Approved billing identities and matter references | Bill, receipt, reconcile, prepare payments | Separate payment approval. No general file access |
| External counsel | Explicit short-lived matter and document grants | Read approved copies and provide limited notes | No firm search or onward sharing |
| Auditor | Scoped event and reconciliation records | Inspect control history | No content access unless separately approved |
| Client, future | Explicitly released copies only | Receive approved report or statement | No internal credentials or direct matter access in this phase |

A lawyer with an assignment and no grant receives a **missing access** task through an authorised supervisor. A grant without an assignment does not subscribe the person to reminders. A departing lawyer loses sessions, queued alerts, search hits and file links. The firm keeps the work and reassigns upcoming dates.

## 5. What to design now and what to decide before building

**Storage recommendation.** Use one PostgreSQL database for firm operations, private object storage for immutable evidence, and keep Daftar’s public legal index outside the private store. Start with one application and separate worker processes. Use one transaction for schedule changes, access decisions and queued notices. No external search cluster or paid agent is needed to look up a date.

**Scope.** The complete reference model includes optional areas so decisions now do not block growth. Start a future pilot with one office, identity, controlled intake, the case register, document verification, original custody, diary, internal reminders and audit. Introduce billing and payment controls after finance approval. Introduce external messaging only after a privacy and provider review. Existing research has a separate integration boundary. The tables are internal records, not screens.

**Choices for the firm.** The defaults assume one or several offices, Pakistan time, PKR, English and Urdu, a lead per matter, and an 18:00 previous-day reminder. Confirm retention periods, approved channels, conflict procedure, case-type dictionaries, date conventions, storage location, finance controls, accessibility and regional languages with the actual firm. No statutory deadline, automatic tax rate, court connection, external client portal, payroll, pension or full general-purpose ERP is presumed.

**Deliverable boundary.** These files specify a proposed database. No schema was applied, no application flow was changed, no data was migrated and no communication was sent. See [Operations](Operations.md) for the proposed backend responsibilities and future mapping. The separate [research notes](Sources.md) distinguish court examples from design choices.
