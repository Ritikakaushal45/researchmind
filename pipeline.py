"""Planner: which sections to write, and which angle each paragraph takes."""
from config import PAGE_WORDS

SECTION_LIBRARY = [
    ("Introduction", "background, importance, objectives and relevance of the topic"),
    ("Background and Context", "history, origin and development of the topic"),
    ("Key Concepts and Definitions", "core terms, concepts and principles"),
    ("Major Research Findings", "the main findings, evidence and results reported in the sources"),
    ("Methods and Technologies", "techniques, tools, methods and technologies used"),
    ("Applications and Use Cases", "real-world applications and examples"),
    ("Benefits and Opportunities", "advantages, benefits and opportunities"),
    ("Challenges and Limitations", "challenges, risks, limitations and open problems"),
    ("Ethical and Practical Considerations", "ethical, social, legal and practical issues"),
    ("Case Studies and Examples", "specific case studies, examples and statistics"),
    ("Future Directions", "emerging trends and future research directions"),
    ("Conclusion", "summary of key points and final remarks"),
]

ANGLES = [
    "give a clear overview and explain the main idea",
    "present specific evidence, data and findings from the sources",
    "describe concrete examples, cases or applications",
    "analyse causes, mechanisms and relationships",
    "discuss implications, significance and impact",
    "discuss limitations, disagreements or gaps in the evidence",
]
CONCLUSION_ANGLES = [
    "summarise the main findings of the report",
    "explain the overall significance and implications",
    "acknowledge limitations of the available evidence",
    "suggest directions for future work",
    "give final concluding remarks",
]

# level name -> (library indices, paragraphs per section)
LEVELS = {
    "Quick test": ([0, 3, 7, 11], 2),
    "Standard": ([0, 1, 3, 5, 7, 11], 3),
    "Long": ([0, 1, 2, 3, 4, 5, 7, 10, 11], 4),
    "Very long": (list(range(12)), 5),
}


def estimate(level: str, words_per_par: int = 130) -> dict:
    idx, n = LEVELS[level]
    paras = len(idx) * n
    words = paras * words_per_par
    return {"paragraphs": paras, "words": words, "pages": max(1, round(words / PAGE_WORDS))}


def plan_sections(level: str) -> list[dict]:
    idx, n = LEVELS[level]
    plan = []
    for num, i in enumerate(idx, start=1):
        name, hint = SECTION_LIBRARY[i]
        angles = CONCLUSION_ANGLES if name == "Conclusion" else ANGLES
        plan.append({"heading": f"{num}. {name}", "name": name, "hint": hint,
                     "angles": angles[:n]})
    return plan
