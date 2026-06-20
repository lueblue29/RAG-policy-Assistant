import os
from fpdf import FPDF

os.makedirs("./data/policies", exist_ok=True)

policies = {
    "Remote_Work_Policy.pdf": "Remote Work Policy\n1. Eligibility: Full-time employees after 90 days.\n2. Equipment Allowance: One-time stipend of $500 for home office setup.\n3. Core Hours: 10:00 AM to 2:00 PM EST.",
    "Travel_Policy.pdf": "Travel Policy\n1. Flights: Must book through TripActions. Economy class for domestic.\n2. Meal Per Diem: Granted a daily meal per diem of $75.",
    "IT_Security_Policy.pdf": "IT Security Policy\n1. Passwords: Minimum 14 characters. Change every 90 days.\n2. Device Security: Laptops must be encrypted using BitLocker or FileVault."
}

for filename, content in policies.items():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt=content)
    pdf.output(os.path.join("./data/policies", filename))
print("✅ Synthetic policy PDFs generated in ./data/policies/")