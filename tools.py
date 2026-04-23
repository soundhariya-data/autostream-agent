# tools.py
# Contains the tool the agent calls when a user is ready to sign up.

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Mock API call to capture a qualified lead.
    In production, this would POST to your CRM (HubSpot, Salesforce, etc.)
    
    This function must ONLY be called when all three values are present.
    The agent is responsible for collecting them before calling this.
    """
    # Validate — never fire with incomplete data
    if not name or not email or not platform:
        return "ERROR: Cannot capture lead — missing required fields."
    
    if "@" not in email:
        return "ERROR: Invalid email address provided."
    
    # Simulate the API call
    print("\n" + "="*50)
    print("LEAD CAPTURED SUCCESSFULLY")
    print("="*50)
    print(f"  Name:     {name}")
    print(f"  Email:    {email}")
    print(f"  Platform: {platform}")
    print("="*50 + "\n")
    
    return (
        f"Your details have been captured successfully! "
        f"Our team will reach out to {email} shortly to get you started "
        f"with AutoStream's Pro plan for your {platform} channel."
    )