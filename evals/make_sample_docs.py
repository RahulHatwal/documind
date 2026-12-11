"""Builds the sample PDFs used by the demo, the tests and the RAGAS eval set.

The content is fictional (company "Northwind Labs") and written so that some
questions need exact identifiers (keyword search), some need paraphrase
matching (semantic search) and some need facts from two pages (multi-hop).
"""
import sys
from pathlib import Path

import pymupdf

HANDBOOK = [
    ("Northwind Labs Employee Handbook", """This handbook describes the policies that apply to all full-time employees of Northwind Labs. Contractors are covered by their individual statements of work unless a section says otherwise. The handbook is owned by the People Operations team and is reviewed every January.

Working hours. Core collaboration hours are 10:00 to 16:00 in the employee's local time zone. Outside core hours employees may arrange their schedule freely, provided they work an average of 40 hours per week over a four-week period.

Remote work. Employees may work remotely up to three days per week. Fully remote arrangements require written approval from both the line manager and the Head of People Operations, and are reviewed every six months."""),
    ("Leave Policy (POL-2024-031)", """Annual leave. Full-time employees receive 24 working days of paid annual leave per calendar year. Leave accrues monthly at two days per month. Up to five unused days may be carried over into the next year; carried-over days expire on 31 March.

Sick leave. Employees receive 12 days of paid sick leave per year. A medical certificate is required for absences longer than three consecutive working days.

Parental leave. Primary caregivers receive 26 weeks of fully paid parental leave. Secondary caregivers receive 6 weeks of fully paid leave, which must be taken within the first year after the birth or adoption.

Contractors are not eligible for paid annual leave, sick leave or parental leave under this policy."""),
    ("Travel and Expense Policy (POL-2024-117)", """Approval. All business travel must be approved in the Atlas travel tool before booking. Trips outside the employee's home country also require approval from a department director.

Flights. Economy class is required for flights under six hours. Premium economy may be booked for flights of six hours or longer. Business class requires written approval from the Chief Financial Officer.

Lodging. The nightly hotel limit is 180 USD in standard cities and 260 USD in high-cost cities. The list of high-cost cities is maintained by Finance and includes London, New York, Zurich, Tokyo and Singapore.

Meals. Employees may claim up to 75 USD per day for meals while travelling. Alcohol is not reimbursable.

Submitting expenses. Expense reports must be submitted within 30 days of the end of the trip, with itemised receipts for every expense above 25 USD. Reports submitted after 60 days will not be reimbursed."""),
    ("Equipment and Learning", """Equipment. New employees receive a laptop chosen from the standard catalogue and a one-time home-office allowance of 500 USD. Equipment remains the property of Northwind Labs and must be returned within 10 working days of the last day of employment.

Learning budget. Each employee has an annual learning budget of 1,200 USD for courses, books and conferences. Unused budget does not carry over. Conference travel paid from the learning budget still follows the Travel and Expense Policy (POL-2024-117).

Certifications. Northwind Labs pays the exam fee for one professional certification per year in addition to the learning budget, provided the certification is relevant to the employee's role."""),
    ("Code of Conduct and Reporting", """Conflicts of interest. Employees must disclose any outside business interest that could conflict with their duties to the Ethics Committee within 14 days of it arising.

Gifts. Employees may accept gifts from business partners with a value up to 50 USD. Gifts above this value must be declined or reported to the Ethics Committee.

Reporting concerns. Concerns can be reported to a manager, to People Operations, or anonymously through the SpeakUp hotline. Northwind Labs prohibits retaliation against anyone who reports a concern in good faith."""),
]

SECURITY = [
    ("Northwind Labs Information Security Policy (SEC-7)", """This policy applies to all employees, contractors and third parties with access to Northwind Labs systems. It is owned by the Chief Information Security Officer (CISO) and approved annually by the Security Steering Group."""),
    ("Access Control", """Multi-factor authentication (MFA) is mandatory for all company accounts. Hardware security keys are required for administrators and for anyone with production access.

Access follows the principle of least privilege. Access rights are reviewed every quarter by the system owner. Accounts of departing staff must be disabled within 4 hours of their last working hour.

Passwords must be at least 14 characters long and stored only in the approved password manager. Password rotation is not required unless a compromise is suspected."""),
    ("Data Classification and Retention", """Data is classified as Public, Internal, Confidential or Restricted. Customer personal data is always Restricted. Restricted data must be encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.

Retention. Application logs are kept for 90 days. Security audit logs are kept for 1 year. Customer data is deleted within 30 days after contract termination unless the law requires longer retention."""),
    ("Incident Response", """Any suspected security incident must be reported to the security team at security@northwind.example within 1 hour of discovery. The on-call security engineer triages the report and assigns a severity from SEV-1 (critical) to SEV-4 (low).

For a SEV-1 incident, the CISO must be notified immediately and an incident commander is appointed. If personal data is affected, the Data Protection Officer decides within 48 hours whether regulators must be notified; regulators must be notified within 72 hours of discovery where required.

A blameless post-incident review is held within 5 working days for every SEV-1 and SEV-2 incident."""),
]


def build(sections, path: Path) -> None:
    doc = pymupdf.open()
    for title, body in sections:
        page = doc.new_page()
        html = f"<h2>{title}</h2>" + "".join(f"<p>{p}</p>" for p in body.split("\n\n"))
        page.insert_htmlbox(pymupdf.Rect(60, 60, 540, 780), html, css="* {font-family: sans-serif; font-size: 11pt;}")
    doc.save(path)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "corpus")
    out.mkdir(parents=True, exist_ok=True)
    build(HANDBOOK, out / "Northwind_Employee_Handbook.pdf")
    build(SECURITY, out / "Northwind_Security_Policy.pdf")
    print("wrote", list(out.glob("*.pdf")))
