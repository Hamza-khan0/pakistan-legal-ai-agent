"""Exact locators and start anchors in already collected primary authority text."""

LOCAL = {
    # Authority ID: (existing passage suffix, start anchor in normalized text)
    "bailable": ("5bc1546c1d86c5c22f1fa86", "496. In what cases"),
    "nonbailable": ("90be5217a373f200c9737a4", "497. When bail"),
    "further_inquiry": ("90be5217a373f200c9737a4", "(2) If it appears"),
    "bail_presence": ("91b735bb236dad4dfb10197", "498-A. No bail"),
    "signature": ("b2394eba90a9b1a0d2314db", "78. Proof of signature"),
    "attestation": ("b2394eba90a9b1a0d2314db", "79. Proof of execution"),
    "primary": ("d4e77ed63f0a3c890b8eaa5", "75. Proof of documents"),
    "secondary_possession": ("a65e666a5bb3e32d1da86ec", "(a) when the original"),
    "secondary_loss": ("a65e666a5bb3e32d1da86ec", "(c) when the original"),
    "dishonour": ("48bcc3c6f188cbd84e4ac6e", "92. Dishonour by non-payment"),
    "nonacceptance": ("48bcc3c6f188cbd84e4ac6e", "91. Dishonour by non-acceptance"),
    "excused_presentment": ("7b06f394ced112b60d5c9f7", "76. When presentment unnecessary"),
    "notice_dishonour": ("d153380db7cd7292fb50201", "93. By and to whom"),
    "injunction": ("5a80140ae335248d157f662", "(c) grant a temporary injunction"),
    "receiver": ("5a80140ae335248d157f662", "(d) appoint a receiver"),
    "execution_court": ("7772cce2a5c8e56e373d297", "38. Court by which"),
    "transfer_decree": ("dc734f2e401517a63622dfe", "39. Transfer of decree"),
    "execution_sale": ("20350f9f85e6cd2fb8449fb", "92. Sale when"),
    "police_detention": ("ad5cc50d38dfde496a28715", "61. Persons arrested"),
    "police_witness": ("89c21173771f1c5e367469f", "161. Examination of witnesses"),
    "police_statement": ("89c21173771f1c5e367469f", "162. Statements to police"),
    "magistrate_statement": ("72dc5efa05b5eb4e9a7c4dd", "164. Power to record"),
}

JUDGMENTS = {
    "shc_identification": ("0003447d5a8705e7", "It is a well-settled principle laid down by the superior courts"),
    "shc_instigation": ("0003a5ab8c535056", "Whether he was present at the scene"),
    "shc_attestation": ("072544411a1b65a5", "12. As discussed above"),
    "shc_loss": ("137fbaf729eb0da7", "Article 75 provides that documents must ordinarily be proved"),
    "shc_production_notice": ("2ec079b0393280b2", "For clarity, Article 76(a) stipulates"),
}

FBR_URL = "https://download1.fbr.gov.pk/Docs/2026724177725705IncomeTaxOrdinanace2001.pdf"
FBR_FILE = "FBR Income Tax Ordinance as amended through June 2026.pdf"
FBR_SHA256 = "1b611d31c667107a65d3d47a97e163df2ee8ba403952930f527db11d40b32c8b"
FBR = {
    "tax_return": (241, r"114\.\s*Return of income"),
    "tax_amend": (266, r"122\.\s*Amendment of assessments"),
    "tax_advance": (321, r"147\.\s*Advance tax paid by the taxpayer"),
    "tax_refund": (382, r"170\.\s*Refunds"),
    "tax_delay": (383, r"171\.\s*Additional payment for delayed refunds"),
}

# The catalogue clips at PDF page boundaries. These provisions require the
# continuation to expose the condition or exception used by the annotations.
CONTINUATIONS = {
    "police_statement": (90, "Provided further"),
    "bail_presence": (174, "499. Bond"),
    "attestation": (44, "80. Proof"),
}

EVIDENCE_ANCHORS = {
    "bailable": "is prepared at any time",
    "nonbailable": "but he shall not be so released",
    "further_inquiry": "but that there are sufficient grounds for further inquiry",
    "bail_presence": "any person who is not in custody or is not present in Court",
    "signature": "the signature or the handwriting of so much",
    "attestation": "it shall not be used as evidence until two attesting witnesses",
    "primary": "Documents must be proved by primary evidence",
    "secondary_possession": "and when after the notice mentioned in Article 77",
    "secondary_loss": "when the original has been destroyed or lost",
    "dishonour": "makes default in payment upon being duly required",
    "nonacceptance": "makes default in acceptance",
    "excused_presentment": "if, after maturity, with knowledge",
    "notice_dishonour": "must give notice that the instrument has been so dishonoured",
    "injunction": "grant a temporary injunction",
    "receiver": "appoint a receiver of any property",
    "execution_court": "by the Court which passed it",
    "transfer_decree": "actually and voluntarily resides or carries on business",
    "execution_sale": "Where no application is made under rule 89",
    "police_detention": "exceed twenty-four hours",
    "police_witness": "may examine orally any person supposed",
    "police_statement": "if duly proved, may be used to contradict such witness",
    "magistrate_statement": "record any statement or confession made to him",
    "shc_identification": "his belated nomination without a proper judicial identification parade",
    "shc_instigation": "remains a matter for determination at the trial",
    "shc_attestation": "And mere production of one",
    "shc_loss": "Trial courts must give reasons",
    "shc_production_notice": "when, after the notice mentioned in Article 77",
    "tax_return": "(a) every company",
    "tax_amend": "the Commissioner may amend an assessment order",
    "tax_advance": "This section does not apply to an individual",
    "tax_refund": "A taxpayer who has paid tax in excess",
    "tax_delay": "Where a refund due to a taxpayer is not paid",
}
# Stop before the following section, editorial matter, or irrelevant material.
END_BEFORE = {
    "bailable": "Provided, further",
    "nonbailable": "(2) If it appears",
    "signature": "79. Proof of execution",
    "secondary_possession": "(b) when",
    "secondary_loss": "(d) when",
    "nonacceptance": "92. Dishonour",
    "injunction": "(d) appoint",
    "receiver": "(e) make",
    "execution_court": "39. Transfer",
    "police_detention": "62. Police to report",
    "police_witness": "162. Statements",
    "shc_identification": "6. Despite",
    "shc_instigation": "5- For the foregoing reasons",
    "shc_attestation": "Interestingly, neither",
    "shc_loss": "rather than deferring objections",
    "shc_production_notice": "Therefore, Article 77 operates",
    "tax_return": "1Clause",
    "tax_amend": "1 Sub-section",
    "tax_advance": "1 The words",
    "tax_refund": "(3) Where",
    "tax_delay": "(2) For the purposes",
}
