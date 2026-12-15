# Research notes and boundaries

Design research for Daftar, 16 December 2026. These sources inform the proposed workflow. A portal shows how one institution presents information. It does not establish a universal procedure, grant access to private records or authorise automated collection. No live court feed is assumed.

## How Pakistani courts identify work

| Evidence | Consequence for the design |
|---|---|
| [District Courts of Sindh case search](https://cases.districtcourtssindh.gos.pk/) and [advocate-wise cause list](https://cases.districtcourtssindh.gos.pk/advocatewise) present case and listing lookups | Store the district, court, category, identifying number, year and date. Let a clerk work by lawyer or court as well as by firm file |
| The [Sindh High Court website](https://sindhhighcourt.gov.pk/) provides case and cause-list facilities. The [Islamabad High Court FAQ](https://mis.ihc.gov.pk/frmFaqs) describes case details including bench, institution and hearing history | Keep the client’s instruction, each proceeding, its identifiers and each dated hearing distinct. Allow a multi-judge bench and retain prior appearances |
| [Islamabad High Court cause lists](https://mis.ihc.gov.pk/frmCausLst) distinguish multiple kinds of list. The [objections page](https://mis.ihc.gov.pk/frmObjctn) illustrates a separate registry workflow | Retain list kind, edition, publication evidence, serial and discrepancy. Track each submission, objection and corrective filing separately |
| A [Sindh High Court order sheet](https://caselaw.shc.gov.pk/caselaw/view-file/MTgxNzEwY2Ztcy1kYzgz#page=1) identifies a court application and police reference. [Another order sheet](https://caselaw.shc.gov.pk/caselaw/view-file/MjY4MTAxY2Ztcy1kYzgz#page=2) illustrates dated procedural history and appearances | Keep the FIR or crime number and police station separate from court numbering. Keep the appearance on a specific date separate from the continuing representation |
| [Lahore High Court Rules and Orders, volume I](https://library.lhc.gov.pk/pdf/RulesAndOrders/Volume1.pdf#page=21) illustrates civil pleadings. The [Sindh High Court draft original-side rules](https://sindhhighcourt.gov.pk/laws/SHC_RULES_Draft.pdf#page=71) illustrate local vocabulary including vakalatnama. [Sindh criminal court rules](https://www.sindhhighcourt.gov.pk/downloads/source_files/crcr12.pdf#page=64) discuss copies | Offer plain document labels, authority to act, copy requests and return receipts. The draft is used only for vocabulary. Punjab procedure is not a default for Sindh |

## Professional safeguards and office practice

- [Pakistan Bar Council, Legal Practitioners and Bar Councils Rules, Chapter XII, rules 147–150](https://pakistanbarcouncil.org/storage/acts/Bar%20Council%20Rules.pdf#page=56) address interests, conflicts and separation and reporting of client property. These inform protected conflict checks, human decisions, separate client ledgers, receipt evidence and original handovers. The detailed ledger, access roles and sign-offs are design choices.
- [Pakistan Code, Qanun-e-Shahadat Order, Article 9](https://pakistancode.gov.pk/pdffiles/administrator32b2d132138b421a65ab547a15ecd6ae.pdf#page=12) addresses professional communications, with qualifications. This motivates restricted access, controlled disclosure and minimal alerts. Software cannot decide privilege or applicable exceptions merely from a document label.
- [Clio’s client intake stages](https://www.clio.com/blog/client-intake-process-stages/) provide a comparative practice-management checklist for enquiries, consultations and engagement. This is an industry example, with no authority over Pakistani legal practice.

## Technology choices

- [OCRmyPDF cookbook](https://ocrmypdf.readthedocs.io/en/latest/cookbook.html) describes handling pages with existing text and limitations of OCR sidecar output. [Tesseract language data](https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html) includes Urdu. The design accounts for every source page, keeps native and recognised text distinct and requires local evaluation. Language availability gives no accuracy guarantee for court stamps or handwritten dates.
- [PostgreSQL row security](https://www.postgresql.org/docs/current/ddl-rowsecurity.html) describes restrictions and bypasses for owners and privileged roles. The proposed application identity is deliberately limited. Database policies need separate protection for external objects, workers and exported copies.
- [WhatsApp Business Messaging Policy](https://business.whatsapp.com/policy) covers recipient permission, opt-outs and business-initiated templates. [Meta’s template reference](https://developers.facebook.com/docs/graph-api/reference/whats-app-business-account/message_templates) and [message status notifications](https://www.postman.com/meta/whatsapp-business-platform/request/rgtfq23/message-status-update-notifications) inform the distinction between choosing an outbound template and processing inbound delivery events. Recheck the applicable provider, product rules, template classification and local requirements before any future use. The design assumes no existing endpoint is safe to reuse.

## Existing project and remaining decisions

The integration sketch was based on the repository’s [case API](../../legal_ai/app.py), [workspace](../../legal_ai/workspace.py), [research coordinator](../../legal_ai/system.py) and [web client](../../web/). This was a source review only. It did not require reading live client records.

Before implementation, have the actual firm verify court-specific vocabulary, representative paper bundles, language variants, working-day and limitation rules, delegated authority, conflict procedures, document custody, retention, communications and finance treatment. Verify current amendments and official texts for its practice and jurisdiction. The proposed example dates, reminders, permission defaults, staffing, invoice amounts, capacity and recovery targets are illustrative. This is a database design, not legal or accounting advice or evidence of lawyer validation.
