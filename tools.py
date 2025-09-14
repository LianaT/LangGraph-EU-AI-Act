from langchain.tools import tool
from vector_store import PDFVectorStore
from typing import Dict

# Initialize vector store lazily
_vector_store = None

def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = PDFVectorStore()
    return _vector_store

@tool
def query_eu_ai_act(query: str) -> str:
    """
    Query the EU AI Act document for relevant information.
    """
    vector_store = get_vector_store()
    results = vector_store.query_pdf(query)
    
    if not results or not results['documents']:
        return "No relevant information found in the EU AI Act."
    
    # Return the most relevant document chunks
    return "\n\n".join(results['documents'][0])

@tool
def validate_compliance_report(report: str, chat_history: list = None) -> Dict:
    """
    Validate the final compliance report against the EU AI Act before showing it to the user.
    Uses semantic search to compare report sections against relevant EU AI Act requirements.
    
    Args:
        report (str): The final report to be validated
        chat_history (list, optional): List of previous chat messages
        
    Returns:
        Dict: Validation result containing 'valid' (bool) and 'reason' (str) fields
    """
    if chat_history is None:
        chat_history = []
    
    # Key aspects that must be validated, with their specific queries
    validation_checks = {
        "risk_classification": {
            "section": "Risk Classification Analysis",
            "query": "What are the risk categories and classification criteria in the EU AI Act?"
        },
        "compliance_requirements": {
            "section": "Compliance Requirements",
            "query": "What are the mandatory compliance requirements for AI systems?"
        },
        "technical_documentation": {
            "section": "Technical Documentation",
            "query": "What technical documentation is required under the EU AI Act?"
        },
        "human_oversight": {
            "section": "Human Oversight",
            "query": "What are the human oversight requirements in the EU AI Act?"
        },
        "transparency": {
            "section": "Transparency",
            "query": "What are the transparency obligations under the EU AI Act?"
        }
    }
    
    missing_requirements = []
    
    # Extract the risk classification from the report
    risk_level = None
    risk_levels = ["unacceptable risk", "high risk", "limited risk", "minimal risk", "no risk"]
    for level in risk_levels:
        if level in report.lower():
            risk_level = level
            break
    
    if not risk_level:
        return {
            "valid": False,
            "reason": "Could not determine the AI system's risk classification in the report."
        }
    
    # Validate each aspect
    for aspect, check_info in validation_checks.items():
        # Get relevant section from EU AI Act
        eu_act_content = query_eu_ai_act(check_info["query"])
        
        # Find the corresponding section in the report
        section_start = report.find(check_info["section"])
        if section_start == -1:
            missing_requirements.append(check_info["section"])
            continue
            
        # Extract the section content (until the next section or end)
        next_section_start = float('inf')
        for other_check in validation_checks.values():
            pos = report.find(other_check["section"], section_start + len(check_info["section"]))
            if pos != -1 and pos < next_section_start:
                next_section_start = pos
        
        section_content = report[section_start:next_section_start if next_section_start != float('inf') else None]
        
        # Query the EU AI Act with the section content to check coverage
        coverage_check = query_eu_ai_act(f"Does this comply with {risk_level} requirements? Content: {section_content}")
        
        # If the coverage check indicates missing requirements, add to missing list
        if "no relevant information" in coverage_check.lower() or "does not comply" in coverage_check.lower():
            missing_requirements.append(check_info["section"])
    
    if missing_requirements:
        return {
            "valid": False,
            "reason": f"The following sections need more detail according to EU AI Act requirements: {', '.join(missing_requirements)}"
        }
    
    return {
        "valid": True,
        "reason": "Report successfully validated against EU AI Act requirements."
    }