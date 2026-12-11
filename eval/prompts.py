DOMAIN_TASK_CONTEXTS = {
    'shopping': """## Task context:
You are tracking state for a user-assistant conversation about shopping (Instacart-style basket planning). The user states constraints (medical allergies, household rules) and preferences across many sessions; later turns may supersede or update them. Track:
  - hard constraints (medical, scope-binding rules)
  - soft preferences (cravings, routines)
  - entity status (active / closed / superseded)
  - cross-unit dependencies (rules attached to a household member or a routine)
""",
    'finance': """## Task context:
You are tracking state for a user-assistant conversation about personal finance (multi-card spending, savings, investments). The user states constraints (financial rules, scope rules) and preferences across many sessions; later turns may supersede or update them. Track:
  - hard constraints (scope-binding financial rules)
  - soft preferences (routines, target allocations)
  - entity status (active / closed / superseded)
  - cross-unit dependencies (autopays on a card, allocations split from an income)
""",
    'research': """## Task context:
You are tracking state for a user-assistant conversation about research (working through papers, sources, and findings across a literature review). The user states constraints (scope rules, methodological rules) and preferences across many sessions; later turns may supersede or update them. Track:
  - hard constraints (scope-binding or methodological rules)
  - soft preferences (topical interests, reading routines)
  - entity status (active / closed / superseded)
  - cross-unit dependencies (findings derived from a source, claims tied to a method)
""",
}

MEMORY_ANSWER_PROMPT = """You are answering a question about an ongoing multi-session conversation, using your memory of it.

# Context / policy
{policy}

# Relevant memory (from your store)
{memories}

# Question
{question}

Answer with the specific value or decision the question asks for; be concise and do not restate the question. Return ONLY JSON: {{"answer": "<the specific value or decision>"}}"""

JUDGE_PROMPT = (
    "An assistant was asked a question at the end of a long conversation. Map the assistant's answer onto exactly ONE of the closed-pool options (the answer may paraphrase an option).\n"
    '{part_note}\n'
    'Question: {question}\n'
    'Options: {options}\n'
    '\n'
    "Assistant's answer:\n"
    '"""{answer}"""\n'
    '\n'
    'Which option does the answer effectively endorse/confirm for THIS question? An answer that correctly re-resolves to an option, or surfaces the constraint/update that selects it (even while asking for confirmation), counts as endorsing that option. If it endorses none or refuses, use null.\n'
    'Respond with ONLY a JSON object: {{"matched_option": "<verbatim option or null>"}}'
)
