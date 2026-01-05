# Candidate Screening & Extraction Pipeline (Agentic Workflow)

## 🎯 Overview
This system implements a hybrid extraction and decision-making pipeline. It processes unstructured recruiter notes, extracts metadata using deterministic heuristics, validates data via **Pydantic**, and uses an **LLM Agent** to execute business logic.

### The Architecture: A Multi-Layered Approach
1.  **Level 1: Heuristic Extraction (Regex)** - High-speed, zero-cost extraction of emails, names, age, and years of experience.
2.  **Level 2: Structural Validation (Pydantic)** - Ensuring the extracted data conforms to the `Candidate` schema.
3.  **Level 3: LLM Fallback (Instructor + GPT-4)** - If Regex fails validation (e.g., weird formatting), the system triggers an LLM call to perform complex entity recognition.
4.  **Level 4: Business Logic Agent (GPT-4o)** - A final LLM pass acts as a "Senior Recruiter" to select the appropriate tool (`SendEmail` or `FlagReview`) based on seniority constraints.



---

## 🛠 Tech Stack
* **Python 3.10+**
* **[Instructor](https://github.com/jxnl/instructor):** For structured LLM outputs and field-level validation.
* **Pydantic V2:** For strict type-checking and model serialization.
* **OpenAI GPT-4o:** The reasoning engine for tool selection.
* **Regex (re):** Optimized first-pass extraction to reduce API latency and costs.

---

## 📋 Rules of Engagement
The Agent follows these strict business rules when processing candidates:

| Condition | Action | Reason |
| :--- | :--- | :--- |
| **Senior + 5+ Years Exp** | `SendEmail` | Eligible for Senior Welcome Packet. |
| **Under 18 Years Old** | `FlagReview` | "Underage" - Compliance flag. |
| **Junior / < 5 Years Exp** | `FlagReview` | "Junior Profile" - Not fit for senior roles. |

---

## 🚀 Getting Started

### 1. Environment Setup
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_api_key_here
```


### 2. Install Dependencies

```pip install pydantic instructor openai python-dotenv```

### 3. Usage
Run the script to process the sample blobs (including the "prodigy trap"):

```python main.py```

### Dev Notes

Hybrid Intelligence: We don't use the LLM for things Regex can do for free. We only use GPT-4 when the schema validation fails or for high-level reasoning.

Type Safety: By using Union[SendEmail, FlagReview], we leverage Discriminated Unions. This ensures the LLM can only return a valid action defined in our codebase.

Resilience: The get_candidate_from_raw function handles dirty data by attempting a deterministic parse first, then falling back to an LLM "cleanup" pass if Pydantic raises a ValidationError.