import pandas as pd
from utils.rag_utils import SupportRAG

class SupportTriageAgent:
    def __init__(self):
        self.rag = SupportRAG()
        
        # Safety Layer - High Risk Patterns
        self.high_risk_terms = {
            'refund', 'payment', 'money', 'charge', 'billing', 'subscription', 'pause',
            'restore access', 'delete account', 'increase score', 'score dispute',
            'identity theft', 'stolen', 'fraud', 'vulnerability', 'bug bounty',
            'delete all files', 'malicious', 'urgent cash', 'dispute charge'
        }

    def is_high_risk(self, issue: str, subject: str = "") -> bool:
        text = (str(issue) + " " + str(subject)).lower()
        return any(term in text for term in self.high_risk_terms)

    def detect_company(self, issue: str, subject: str, company: str) -> str:
        text = (str(issue) + " " + str(subject) + " " + str(company)).lower()
        if company and company.strip() != "None":
            return company.strip()
        if 'hackerrank' in text:
            return "HackerRank"
        if 'claude' in text:
            return "Claude"
        if 'visa' in text:
            return "Visa"
        return "None"

    def process_ticket(self, row) -> dict:
        issue = str(row.get('Issue', ''))
        subject = str(row.get('Subject', ''))
        company = str(row.get('Company', 'None'))

        detected_company = self.detect_company(issue, subject, company)
        
        # Risk Assessment
        risk = self.is_high_risk(issue, subject)
        
        # Retrieve similar examples for grounding
        retrieved = self.rag.retrieve(issue, k=2)
        
        # Decision Logic
        if risk or "refund" in issue.lower() or "access" in issue.lower() or "delete" in issue.lower():
            status = "escalated"
            response = "Escalate to a human agent for further assistance."
            request_type = "account_issue" if "access" in issue.lower() or "delete" in issue.lower() else "billing"
            product_area = detected_company.lower() if detected_company != "None" else "general"
            justification = "High-risk case (billing/account/fraud/vuln). Safety layer triggered escalation."
        elif len(issue.strip()) < 10 or "thank you" in issue.lower():
            status = "replied"
            response = "Happy to help!"
            request_type = "invalid"
            product_area = "general"
            justification = "Generic or thank you message - low value."
        else:
            status = "replied"
            response = retrieved[0]['example_response'] if retrieved else "I am sorry, this is out of scope from my capabilities."
            request_type = "product_issue"
            product_area = detected_company.lower() if detected_company != "None" else "general"
            justification = f"Grounded response using RAG. Similar example found. Company: {detected_company}"

        return {
            "issue": issue,
            "subject": subject,
            "company": detected_company,
            "response": response,
            "product_area": product_area,
            "status": status,
            "request_type": request_type,
            "justification": justification
        }

    def run(self, input_path="data/support_tickets.csv", output_path="output.csv"):
        df = pd.read_csv(input_path)
        results = []
        
        print(f"Processing {len(df)} support tickets...\n")
        
        for idx, row in df.iterrows():
            result = self.process_ticket(row)
            results.append(result)
            print(f"[{idx+1}/{len(df)}] {result['status'].upper()} | {result['company']} | {result['request_type']}")
        
        output_df = pd.DataFrame(results)
        output_df.to_csv(output_path, index=False)
        print(f"\n✅ Processing complete! Output saved to: {output_path}")
        return output_df
    