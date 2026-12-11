"""Plain-language meaning of each stage and suggested next steps (shown on result pages and in the PDF).
Wording follows the Clinical Dementia Rating (CDR) descriptions; it is general information, not advice
for an individual patient."""

GUIDE = [
    {   # CDR 0
        "title": "No signs of dementia found",
        "meaning": "The scan looks like those of people with normal memory and thinking. Everyday life, work "
                   "and hobbies are usually not affected at this stage.",
        "steps": [
            "No action is needed because of this result alone.",
            "If you or your family notice memory problems, see a doctor anyway: a scan is only one part of the picture.",
            "Keep the brain healthy: regular exercise, good sleep, control of blood pressure, sugar and cholesterol, "
            "and staying socially and mentally active.",
        ],
    },
    {   # CDR 0.5
        "title": "Very mild changes",
        "meaning": "Slight but steady forgetfulness, such as misplacing things or forgetting recent conversations. "
                   "Most people still manage daily life on their own. This is the stage where early check-ups help most.",
        "steps": [
            "Book a visit with a neurologist or a memory clinic.",
            "Ask about memory and thinking tests (for example MMSE or MoCA).",
            "Ask about blood tests that rule out treatable causes of forgetfulness, such as low vitamin B12 or thyroid problems.",
            "Plan a follow-up scan, often after 6 to 12 months, to see whether anything changes.",
        ],
    },
    {   # CDR 1
        "title": "Mild dementia",
        "meaning": "Memory loss is clear, especially for recent events, and starts to get in the way of everyday "
                   "tasks such as handling money, appointments or cooking. Some help and reminders may be needed.",
        "steps": [
            "See a neurologist soon for a full clinical assessment.",
            "Ask about treatment options that can ease symptoms and slow their effect on daily life.",
            "Involve family early: plan support at home, safety (driving, cooking, medicines) and financial matters.",
            "Look for local support groups for patients and carers.",
        ],
    },
    {   # CDR 2
        "title": "Moderate dementia",
        "meaning": "Memory loss is severe and the person is often confused about time and place. Help is needed "
                   "with many daily activities, such as dressing, meals and going out.",
        "steps": [
            "Arrange specialist care with a neurologist promptly.",
            "Make the home safe and set up daily support and supervision.",
            "Look after the carers too: support groups and respite care help families cope.",
            "Discuss long-term care plans with the doctor and family.",
        ],
    },
]

NOT_A_DIAGNOSIS = ("This result comes from an academic screening model and is not a diagnosis. Only a doctor can "
                   "diagnose Alzheimer's disease, after an examination, tests and a talk with the patient and family.")
