"""Assistant-authored supervision. A positive denotes a research lead on the supplied intake."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    issue: str
    domain: str
    cue: str
    missing: str
    supplied: str
    remedy: str
    goal: str
    document_goal: str
    record: str


TOPICS = [
    Topic("proof_of_underlying_cheque_debt","commercial_obligations",r"(?=.*\bcheques?\b)(?=.*(?:dishonou?red|insufficient funds|returned unpaid))",
          "underlying_transaction_record",r"invoice|loan agreement|bank statement","civil_recovery","I want to recover the amount that was promised.","I want to establish what the payment instrument was given for before choosing a remedy.","transaction_documents"),
    Topic("service_of_notice","procedural_fairness",r"without (?:issuing|serving|giving|receipt of).{0,35}notice|(?:never|not) (?:served|issued).{0,28}notice|no show.cause notice",
          "proof_of_service",r"acknowledg.{0,12}receipt|postal receipt","challenge_to_adverse_order","I want the adverse action reconsidered.","I want to verify who was served and when before seeking relief.","service_record"),
    Topic("opportunity_to_be_heard","procedural_fairness",r"without (?:being heard|affording.{0,50}(?:hearing|opportunity)|giving.{0,35}opportunity.{0,22}hear)",
          "hearing_record",r"minutes of (?:the )?hearing","challenge_to_adverse_order","I want a fresh opportunity to present my side.","My immediate aim is to find the proceedings and check whether I was called.","service_record"),
    Topic("eligibility_for_regularization","employment",r"(?:appointed|employed|engaged|working).{0,90}(?:contract basis|fixed.term|one.year contract|daily wage)",
          "appointment_terms_and_scheme",r"clause \d|paragraph \d.{0,20}scheme","employment_status_review","I want to find out whether I can seek regular appointment.","I only want a copy of the terms governing my appointment for now.","employment_record"),
    Topic("legal_basis_for_termination","employment",r"(?:his|her|my|their|petitioner.s|respondent.s) (?:services?|employment|appointment) (?:was|were|has been|had been) (?:terminated|withdrawn)|(?:dismissed|removed) (?:him|her|the (?:petitioner|respondent)) from service",
          "disciplinary_charge_and_inquiry",r"inquiry report.{0,30}(?:states|records)","employment_order_review","I want the decision ending the employment reviewed.","I want the appointment and inquiry papers before deciding whether to challenge anything.","employment_record"),
    Topic("entitlement_to_family_maintenance","family",r"(?=.*(?:wife|child|minor|mother|husband|daughter|father))(?=.*(?:maintenance allowance|maintenance (?:for|of|to)|(?:pay|provide|claim|recover).{0,20}maintenance))",
          "needs_and_income_records",r"salary slip|expense statement","maintenance_claim","I want ongoing support for the dependant.","I want to document the expenses and means first.","financial_records"),
    Topic("dower_terms_and_payment","family",r"\b(?:unpaid dower|recovery of (?:the )?dower|dower.{0,65}(?:unpaid|not paid|house|land|payable)|(?:house|land).{0,30}in lieu of dower)\b",
          "marriage_contract_and_payment_proof",r"receipt.{0,20}dower|dower.{0,20}receipt","dower_recovery","I want the promised dower paid or transferred.","I want to verify what was recorded and whether there is evidence of payment.","marriage_and_payment_records"),
    Topic("gift_execution_and_delivery","property",r"(?=.*(?:oral gift|gift deed|gift mutation))(?=.*(?:possession|mother|father|brother|sister|donor|signatur|deceased))",
          "gift_and_possession_history",r"possession receipt|possession memo","title_declaration","I want a disputed claim of ownership determined.","I want to establish the history of the transfer and possession.","title_records"),
    Topic("inheritance_share_and_title","succession",r"(?=.*(?:share|inherited|inheritance|succession))(?=.*(?:estate|deceased father|deceased mother|deceased husband|legal heirs|ancestral property))",
          "heirs_and_title_history",r"family registration certificate|pedigree table","estate_share_claim","I want to establish my share in the estate.","I want to identify the heirs and obtain the property papers before making a claim.","title_records"),
    Topic("tenancy_and_grounds_for_eviction","tenancy",r"(?=.*(?:tenant|landlord|landlady|tenancy|rented premises))(?=.*(?:evict|eject|vacant possession|rent default|default in payment of rent))",
          "tenancy_terms_and_rent_history",r"rent ledger|receipts for the entire","tenancy_proceedings","I want the dispute over possession of the rented premises resolved.","My immediate aim is to reconcile the rent and tenancy records.","tenancy_records"),
    Topic("performance_of_agreement_to_sell","contract",r"(?=.*(?:agreement (?:to sell|of sale)|sale agreement))(?=.*(?:specific performance|balance (?:sale )?consideration|earnest money|sale deed))",
          "agreement_and_performance_dates",r"payment schedule.{0,30}date","specific_performance_review","I want completion of the promised transfer.","I want to verify the payment history and the terms before choosing a remedy.","transaction_documents"),
    Topic("scope_of_arbitration_agreement","contract",r"(?=.*(?:arbitrat(?:ion|or)|arbitral))(?=.*(?:agreement|contract|clause))",
          "arbitration_clause_and_notice",r"clause reads|clause is reproduced","arbitration_procedure_review","I want to determine the proper forum for the contractual dispute.","I want to see the executed clause and correspondence first.","transaction_documents"),
    Topic("valuation_at_compulsory_acquisition","land_acquisition",r"(?=.*(?:acquired|compulsory acquisition|acquisition of land|land acquisition))(?=.*(?:land|property))(?=.*(?:compensation|construction|canal|award|road))",
          "acquisition_notices_and_comparables",r"comparable sale deed","compensation_reference_review","I want to investigate compensation for the acquired property.","I want the acquisition notifications and valuation records first.","acquisition_records"),
    Topic("reliability_of_identification","criminal_evidence",r"(?=.*(?:accused|suspect|applicant|petitioner|witness))(?=.*(?:identification parade|not (?:named|nominated) in the (?:FIR|F\.I\.R)|unknown (?:assailants|culprits)))",
          "first_description_and_parade_record",r"parade (?:report|memo) (?:records|shows)","criminal_evidence_review","I want the identification evidence examined in the criminal proceedings.","I want to reconstruct when and how the witnesses first identified anyone.","police_records"),
    Topic("explanation_for_reporting_interval","criminal_evidence",r"(?=.*(?:F\.?I\.?R\.?|first information report))(?=.*(?:delay of|after (?:a lapse of )?\d+ (?:days|hours)|belatedly lodged))",
          "incident_and_reporting_timeline",r"time of (?:both|incident).{0,40}time of reporting","criminal_evidence_review","I want the timing of the criminal report examined in the proceedings.","I want to verify the timeline and any explanation in the initial police record.","police_records"),
    Topic("basis_for_bail_request","criminal_procedure",r"(?=.*(?:applicant|accused|petitioner))(?=.*(?:seeks|sought|applied for|application for|prayed for).{0,24}(?:pre.arrest|post.arrest|protective|after.arrest|before.arrest)?\s*bail)",
          "custody_and_investigation_status",r"investigation (?:has been|was) completed","bail_application_review","I want to investigate the available route to release or protection from arrest.","I want to verify the arrest and investigation status before choosing a procedural step.","police_records"),
    Topic("tax_notice_and_assessment_basis","tax",r"(?=.*(?:sales tax|income tax|customs duty|federal excise))(?=.*(?:show.cause notice|assessment order|short.paid|tax demand))",
          "tax_period_and_assessment_record",r"tax period from.{0,25}to","tax_order_review","I want the demand and the available challenge reviewed.","I want the assessment and calculation for the relevant tax period first.","assessment_records"),
]
