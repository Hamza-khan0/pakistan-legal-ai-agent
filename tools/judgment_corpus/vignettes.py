"""Fact-only teaching examples adapted from identifiable entries in the labeled text archive.

The evidence anchor locates the start of the source narrative. Each issue and missing item
is an assistant-authored research lead, subject to lawyer review.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Vignette:
    file: str
    anchor: str
    facts: str
    domains: tuple
    issues: tuple
    missing: tuple


EXAMPLES = [
    Vignette("102_C.A_supreme (109).txt", "appellant was appointed as Chowkidar",
             "A municipal employee took a year's leave. A criminal case was registered during the leave. He stayed abroad beyond the end of the leave, was arrested abroad and was later acquitted.",
             ("public employment", "criminal procedure"),
             ("What effect could the acquittal have on an employment proceeding concerning absence?",
              "What rules governed extending leave and returning to duty?"),
             ("The disciplinary charge and the applicable leave rules.",)),
    Vignette("1035_C.A_supreme (193).txt", "passed civil services examinations",
             "A civil service candidate says the commission used the wrong provincial domicile when it ranked him. He challenged the decision and gave an undertaking about seniority during that litigation. Several years passed before his appointment.",
             ("public employment",), ("Can time spent challenging recruitment count toward qualifying service for promotion?",
              "How does the wording of the seniority undertaking affect that claim?"), ("The undertaking, appointment order and promotion rules.",)),
    Vignette("106_C.A_supreme (1093).txt", "performing his duties as Cashier",
             "A bank received a complaint that its cashier failed to credit a payment on the day he received it. The bank charged him, held an inquiry and terminated his employment. The cashier served a grievance notice.",
             ("employment", "industrial relations"), ("Which forum can hear the cashier's grievance?",
              "What evidence and procedure supported the dismissal?"), ("The cashier's actual duties, inquiry record and grievance dates.",)),
    Vignette("114_C.A_supreme (110).txt", "various posts in the",
             "A government project advertised an accountant post. The successful applicant received a one-year appointment that the project repeatedly extended. The government later approved regular posts for project employees.",
             ("public employment",), ("Do the applicant's appointment terms and the later approval make him eligible for regularization?",),
             ("The approval's effective date and post list, and the employee's extension orders.",)),
    Vignette("188_C.A_supreme (1167).txt", "subject land measuring",
             "An adjoining landowner challenged a sale, claiming the two properties shared access and water. The buyer disputes that there was a common passage or water source and denies receiving notice of the claim.",
             ("property", "civil procedure"), ("Can the alleged shared facilities support a pre-emption claim?",
              "What proof of the required demands and notice is available?"), ("Access and irrigation records, witness accounts and dates of the demands.",)),
    Vignette("1413_C.A_supreme (227).txt", "while working as Senior Auditor",
             "A government auditor died in service in 1995. In 2006, the federal government introduced an employment assistance package for eligible relatives of employees who died in service. The auditor's child applied for an appointment under the package.",
             ("public employment", "administrative law"), ("Which version of the scheme applies to a death predating its introduction?",
              "What eligibility and timing conditions apply to the application?"), ("The application date and any transitional provisions.",)),
    Vignette("1306_C.A_supreme (2173).txt", "complainant gave Rs. 70 million",
             "A complainant says he advanced money partly through a bank and partly in cash before witnesses. He says the other party gave him a cheque for a business liability and the bank dishonoured it.",
             ("criminal law", "commercial obligations"), ("What evidence establishes the underlying obligation and purpose for which the cheque was issued?",
              "What evidence bears on the issuer's intent?"), ("The bank return memo, agreement, payment records and witness accounts.",)),
    Vignette("1303_C.A_supreme (2170).txt", "petitioner lodged an FIR",
             "An abduction was reported against unknown people. Police later arrested suspects in a different investigation. The prosecution alleges that they admitted involvement to the investigator and that witnesses identified them before a magistrate as recipients of the ransom.",
             ("criminal evidence",), ("Which parts of the alleged statements can be used in evidence?",
              "How was the identification parade conducted and what opportunity did witnesses have to observe the recipients?"),
             ("The parade proceedings, prior exposure history and any independent recovery evidence.",)),
    Vignette("1640_C.A_supreme (2474).txt", "Date Particulars of the Events",
             "Two prisoners sentenced to death for a 1993 offence later sought a sentence reduction on the basis that they were juveniles at the time of the offence.",
             ("juvenile justice", "criminal procedure"), ("How should age at the time of the offence be established?",
              "Which remission or sentencing procedure applies to an earlier conviction?"), ("Contemporaneous age records and the wording and effective dates of the remission instrument.",)),
    Vignette("1380_C.A_supreme (224).txt", "Respondents filed a suit for declaration",
             "Members of a religious community used land in Jhelum for religious purposes and claim it had been transferred to their predecessor. The authorities acquired the land for low-income housing. The community protested and a revised layout was proposed.",
             ("property", "compulsory acquisition"), ("What interest did the community hold when the land was acquired?",
              "What effect did the revised layout have on the land's acquisition status?"),
             ("The title instrument, acquisition notifications and approved layout.",)),
    Vignette("2255_C.A_supreme (5).txt", "appellant was serving as time scale clerk",
             "A verification committee reported a shortfall in pension payments. The department charged a clerk in connection with the shortfall. The clerk denied the allegations and denied committing fraud.",
             ("public employment", "administrative law"), ("What evidence connects the clerk's own duties and conduct to the shortfall?",
              "What process is required before the department can recover money from him?"), ("The responsibility assignments, payment ledger and inquiry record.",)),
    Vignette("2781_C.A_supreme (973).txt", "petitioner filed nine ejectment petitions",
             "A landlord sought eviction of several tenants for alleged default. After service, the tenants applied for leave to defend. The landlord disputes whether they may cross-examine his witnesses after leave was refused.",
             ("landlord and tenant", "civil procedure"), ("What participation rights survive refusal of leave to defend an eviction claim?",
              "When can a procedural order of the rent controller be challenged?"), ("The precise terms of the controller's order and the applicable tenancy statute.",)),
    Vignette("285_C.A_supreme (1254).txt", "instituted a suit for specific performance",
             "A buyer sued to enforce a sale agreement. The other side invoked an arbitration clause. A party says the appointed arbitrator made an award without giving it an opportunity to present a defence.",
             ("arbitration", "contract", "civil procedure"), ("Was the party properly served and heard before the award?",
              "What procedure and time limit govern a challenge to the award?"), ("Notices, proof of service, the clause and the date the party learned of the proceedings.",)),
    Vignette("1702_C.A_supreme (253).txt", "appellant was served with a show cause",
             "A tax officer alleged that an operator converted waste transformer oil into usable oil at a reclamation plant without excise licensing, sales tax registration or payment of the duties claimed.",
             ("tax", "administrative law"), ("Does the reclamation process fall within the charging provisions in force for the relevant period?",
              "What event gives rise to the asserted excise and sales tax liabilities?"), ("The process description, treatment of the output and dates of the transactions.",)),
    Vignette("2415_C.A_supreme (643).txt", "acquired the land of the respondents",
             "Land was acquired for construction of a drain in Dera Ismail Khan. A notification issued in 1996 was published in 1997. An award followed in 2003. The landowners sought higher compensation.",
             ("compulsory acquisition", "property valuation"), ("Which date controls valuation?",
              "What comparable sales and statutory additions may affect the compensation?"), ("The notification, comparable transactions and the basis used for the award.",)),
]
