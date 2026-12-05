"""Invented Pakistani intakes grounded in identified passages from the law corpus."""
SCENARIOS = [
 ("pk-passage-90be5217a373f200c9737a4","A man is in custody in Hyderabad. His family says he needs continuing hospital treatment. They have a prescription, but they do not have a copy of the police report.",
  "I want to know what information the court needs to consider release.","Post-arrest consultation","criminal_procedure","basis_for_bail_request","bail_application_review","custody_and_investigation_status"),
 ("pk-passage-90be5217a373f200c9737a4","A woman has been arrested in Sindh. Her sister knows the police station and the arrest date but has not seen the offences entered in the FIR.",
  "I want to check the charges and custody papers before deciding what to apply for.","Post-arrest consultation","criminal_procedure","evidence_needed_before_filing","document_request_review","police_records"),
 ("pk-passage-b4785e59b6065542d713b32","A Karachi warehouse operator has held machinery for several years. Another business claims the machines belong to it. The parties disagree about whether delivery transferred ownership or only custody.",
  "I want to establish the ownership of the equipment.","Initial consultation","property","proof_of_title_and_possession","title_declaration","chain_of_title_and_occupation"),
 ("pk-passage-b4785e59b6065542d713b32","A shopkeeper in Sukkur says an adviser acquired an asset while managing the shopkeeper's affairs. The shopkeeper has a receipt but no independent valuation.",
  "I want to reconstruct the transaction before deciding whether to challenge it.","Initial consultation","property","evidence_needed_before_filing","document_request_review","transaction_documents"),
 ("pk-passage-48bcc3c6f188cbd84e4ac6e","A wholesaler presented a customer's cheque in Karachi. The bank declined payment. The customer disputes the balance due under the supply agreement.",
  "I want to investigate recovery of the price of the delivered goods.","Before filing","commercial_obligations","proof_of_underlying_cheque_debt","civil_recovery","underlying_transaction_record"),
 ("pk-passage-48bcc3c6f188cbd84e4ac6e","A Hyderabad supplier has a cheque and invoices. The customer says the cheque was never presented. Neither has produced the relevant bank record.",
  "I only want to establish what happened at the bank before alleging non-payment.","Before filing","commercial_obligations","evidence_needed_before_filing","document_request_review","transaction_documents"),
]
