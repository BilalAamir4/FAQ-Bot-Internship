"""
Generates a synthetic FAQ dataset for the Zynxis AI/ML Internship Program.
Each intent has a canonical answer + multiple paraphrased user questions.
Output: data/zynxis_faq_dataset.csv (columns: text, intent)
Also writes data/intent_answers.json (intent -> canonical answer) for the app.
"""
import csv
import json
import os

PREFIXES = [
    "", "Quick question - ", "Hey, ", "I was wondering, ", "Just curious, ",
    "Could you tell me, ", "I want to know, ", "Can you explain, ", "So, ",
]


def expand(base_questions):
    """Add light prefix-based paraphrase augmentation to reach ~20+ per intent."""
    expanded = list(base_questions)
    for i, q in enumerate(base_questions):
        prefix = PREFIXES[(i + 1) % len(PREFIXES)]
        if prefix:
            lowered = q[0].lower() + q[1:] if q[0].isupper() else q
            expanded.append(prefix + lowered)
    return expanded


INTENTS = {
    "internship_duration": {
        "answer": "The Zynxis AI/ML internship runs for 8 weeks, covering weekly tasks from EDA through NLP and a final capstone project in Week 8.",
        "questions": [
            "How long is the Zynxis internship?",
            "What is the duration of this internship program?",
            "How many weeks does the internship last?",
            "When does the internship end?",
            "Is this an 8 week program?",
            "How long do I need to commit to this internship?",
            "What's the total length of the program?",
            "Does the internship run for two months?",
            "How many weeks total do we have?",
            "Can you tell me the internship timeline length?",
            "What's the start to finish timeframe here?",
            "Is 8 weeks the fixed length or can it vary?",
            "How many weeks are covered start to end?",
            "When did the program start and when will it finish?",
            "Roughly how long will this whole thing take?",
        ],
    },
    "task_submission": {
        "answer": "Weekly tasks should be submitted through the designated submission portal or shared drive by the deadline mentioned in that week's task sheet, usually as a notebook or report file.",
        "questions": [
            "How do I submit my weekly task?",
            "Where should I upload my assignment?",
            "What is the process for submitting internship work?",
            "How do I turn in this week's project?",
            "Where do I send my completed notebook?",
            "Is there a portal to submit tasks?",
            "How should I share my code for review?",
            "What format should I submit my task in?",
            "Do I email my assignment or upload it somewhere?",
            "How do I hand in my weekly deliverable?",
        ],
    },
    "submission_deadline": {
        "answer": "Each week's task deadline is specified in that week's task sheet; typically tasks are due by the end of the assigned week (Sunday night) unless stated otherwise.",
        "questions": [
            "When is the deadline for this week's task?",
            "What time is the submission due?",
            "Is there a strict deadline for tasks?",
            "Can I submit my task a day late?",
            "What happens if I miss the deadline?",
            "How much time do I get per weekly task?",
            "When exactly does each week's task close?",
            "Are weekend submissions allowed?",
            "Do deadlines fall on Sundays?",
            "What's the cutoff time for submissions?",
        ],
    },
    "certificate": {
        "answer": "Interns who complete all 8 weeks of tasks and the final capstone project will receive a certificate of completion from Zynxis.",
        "questions": [
            "Will I get a certificate after this internship?",
            "Do you provide a completion certificate?",
            "How do I earn my internship certificate?",
            "Is a certificate guaranteed at the end?",
            "What are the requirements for getting certified?",
            "Do I need to finish all weeks to get a certificate?",
            "Will Zynxis issue an official certificate?",
            "Is the certificate digital or printed?",
            "When will I receive my certificate?",
            "Does missing a task affect my certificate eligibility?",
        ],
    },
    "stipend": {
        "answer": "This is an unpaid learning-focused internship; no monetary stipend is provided, but interns gain hands-on ML project experience and a certificate.",
        "questions": [
            "Is this internship paid?",
            "Do interns receive a stipend?",
            "Will I get paid for this internship?",
            "Is there any compensation involved?",
            "How much is the internship stipend?",
            "Does Zynxis pay interns monthly?",
            "Is this a paid or unpaid position?",
            "Am I eligible for a salary during this program?",
            "What is the pay structure for interns?",
            "Do I get financial compensation for completing tasks?",
        ],
    },
    "tools_required": {
        "answer": "You'll need Python 3, Jupyter/Colab or an IDE, and libraries like pandas, scikit-learn, NLTK, and Streamlit; specific tools are listed in each week's task sheet.",
        "questions": [
            "What tools do I need for this internship?",
            "Which software should I install?",
            "What programming language is used?",
            "Do I need Jupyter Notebook or Colab?",
            "What Python libraries are required?",
            "Is prior knowledge of Streamlit needed?",
            "What IDE do you recommend for the tasks?",
            "Do I need a GPU for these tasks?",
            "What packages should I have installed?",
            "Which ML libraries are used throughout the program?",
        ],
    },
    "eligibility": {
        "answer": "The internship is open to students and recent graduates with basic Python and machine learning fundamentals; no prior professional ML experience is required.",
        "questions": [
            "Who is eligible to apply for this internship?",
            "Can final year students apply?",
            "Do I need prior ML experience to join?",
            "What are the eligibility criteria?",
            "Is this internship open to beginners?",
            "Do I need a CS degree to qualify?",
            "Can second year students apply for this?",
            "What background is required to join?",
            "Is coding experience mandatory before applying?",
            "Are non-CS students allowed to apply?",
        ],
    },
    "mentor_contact": {
        "answer": "You can reach your assigned mentor via the official Zynxis communication channel (email or Slack/WhatsApp group) shared during onboarding for questions or feedback.",
        "questions": [
            "How do I contact my mentor?",
            "Who do I ask if I have questions about a task?",
            "Is there a mentor assigned to interns?",
            "How can I reach out for help with my project?",
            "Where can I ask technical questions?",
            "Is there a support channel for interns?",
            "How do I get feedback on my submitted work?",
            "Can I message my mentor directly?",
            "What's the best way to escalate an issue?",
            "Who reviews our weekly submissions?",
        ],
    },
    "remote_or_onsite": {
        "answer": "This is a fully remote internship; all tasks, communication, and submissions are handled online.",
        "questions": [
            "Is this internship remote or onsite?",
            "Do I need to visit the office?",
            "Can I complete this internship from home?",
            "Is physical attendance required?",
            "Where is the internship located?",
            "Do interns work virtually?",
            "Is there an in-person component to this program?",
            "Can international students do this remotely?",
            "Is relocation required for this internship?",
            "Are all tasks done online?",
        ],
    },
    "weekly_task_structure": {
        "answer": "Each week focuses on a specific ML topic — starting from EDA and preprocessing, moving through classification, regression, clustering, and NLP, culminating in a Week 8 capstone project.",
        "questions": [
            "What topics are covered each week?",
            "What does the weekly task structure look like?",
            "Can you outline the internship curriculum?",
            "What ML concepts will I learn week by week?",
            "Is there a fixed syllabus for each week?",
            "What is covered in the early weeks?",
            "Does the program cover NLP and deep learning?",
            "What's the general flow of tasks in this internship?",
            "Which topics come before the capstone?",
            "Is clustering part of the curriculum?",
        ],
    },
    "capstone_project": {
        "answer": "The Week 8 capstone requires building a complete end-to-end AI/ML project for Zynxis, including data preparation, model training, evaluation, a deployed interface, a full report, and a 5-minute presentation.",
        "questions": [
            "What is the final capstone project about?",
            "What are the requirements for the Week 8 project?",
            "What should the capstone deliverables include?",
            "Do I need to deploy my final project?",
            "How long should the final presentation be?",
            "Is a project report required for the capstone?",
            "What kind of project can I build for the capstone?",
            "Does the capstone need a deployed app?",
            "What's expected in the final week's submission?",
            "Can I choose my own capstone project idea?",
        ],
    },
    "extension_or_late_policy": {
        "answer": "Extensions are granted only in genuine circumstances and must be requested in advance from your mentor; late submissions without prior approval may affect your certificate eligibility.",
        "questions": [
            "Can I get an extension on a task?",
            "What if I need more time to finish a task?",
            "Is there a late submission policy?",
            "How do I request a deadline extension?",
            "Will I be penalized for late submission?",
            "Can deadlines be pushed for valid reasons?",
            "What happens if I submit after the deadline?",
            "Is there any grace period for submissions?",
            "Who do I ask for a task extension?",
            "Are late tasks still accepted?",
        ],
    },
    "team_or_individual": {
        "answer": "The internship tasks and the capstone project are completed individually, though you're welcome to discuss concepts with peers.",
        "questions": [
            "Do I work in a team or individually?",
            "Is this internship a group project?",
            "Can I collaborate with other interns on tasks?",
            "Are we assigned into teams?",
            "Is the capstone a solo project?",
            "Can I pair up with a friend for the tasks?",
            "Do we work independently throughout?",
            "Is teamwork required for this program?",
            "Are group submissions allowed?",
            "Do interns get grouped for the final project?",
        ],
    },
    "grading_evaluation": {
        "answer": "Tasks are evaluated based on correctness, code quality, and clarity of analysis; the capstone is additionally graded on deployment, documentation, and presentation.",
        "questions": [
            "How are our tasks graded?",
            "What criteria is used to evaluate submissions?",
            "Is there a grading rubric for tasks?",
            "How is the capstone project evaluated?",
            "What matters most in evaluation, code or results?",
            "Do presentation skills affect my grade?",
            "Is documentation considered during evaluation?",
            "How strict is the grading for weekly tasks?",
            "What are mentors looking for in submissions?",
            "Does code quality affect my final evaluation?",
        ],
    },
    "recommendation_letter": {
        "answer": "Interns who perform exceptionally well and complete the program successfully may request a letter of recommendation from Zynxis.",
        "questions": [
            "Can I get a recommendation letter?",
            "Does Zynxis provide LORs after the internship?",
            "How do I request a reference letter?",
            "Is a recommendation letter guaranteed?",
            "Who do I ask for a LOR?",
            "Can top performing interns get a reference?",
            "Will my mentor write me a recommendation?",
            "Is a letter of recommendation part of the program?",
            "Do I need to request the LOR separately?",
            "Can I use Zynxis as a reference later?",
        ],
    },
    "prerequisite_courses": {
        "answer": "Basic knowledge of Python programming and introductory statistics/machine learning concepts is recommended before starting; no advanced coursework is mandatory.",
        "questions": [
            "Do I need to complete any courses before starting?",
            "What prerequisites are recommended for this internship?",
            "Should I know machine learning basics beforehand?",
            "Is Python knowledge mandatory before joining?",
            "Do I need statistics background for this program?",
            "What should I study before the internship starts?",
            "Is deep learning knowledge required beforehand?",
            "Can complete beginners handle this internship?",
            "What foundational skills are expected?",
            "Is any certification required before applying?",
        ],
    },
    "technical_support": {
        "answer": "For technical issues (environment setup, library errors, etc.), reach out to your mentor or the internship support channel with details of the error and your setup.",
        "questions": [
            "I'm facing an error, who can help me?",
            "What do I do if my code isn't working?",
            "Is there technical support for interns?",
            "Who fixes environment setup issues?",
            "My library installation failed, what should I do?",
            "How do I report a bug in the task instructions?",
            "Where can I get help debugging my code?",
            "Is there troubleshooting support available?",
            "Who do I contact for setup problems?",
            "Can mentors help with technical errors?",
        ],
    },
    "greeting": {
        "answer": "Hello! I'm the Zynxis Internship FAQ Assistant. Ask me about deadlines, submissions, the capstone project, certificates, or anything else about the program.",
        "questions": [
            "Hi",
            "Hello",
            "Hey there",
            "Good morning",
            "Is anyone there?",
            "Hey, can you help me?",
            "Hello, I have a question",
            "Hi there",
            "Hey",
            "Good evening",
        ],
    },
}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "zynxis_faq_dataset.csv")
    json_path = os.path.join(base_dir, "intent_answers.json")

    rows = []
    answers = {}
    for intent, payload in INTENTS.items():
        answers[intent] = payload["answer"]
        for q in expand(payload["questions"]):
            rows.append((q, intent))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "intent"])
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)

    print(f"Wrote {len(rows)} rows across {len(INTENTS)} intents to {csv_path}")
    print(f"Wrote canonical answers to {json_path}")


if __name__ == "__main__":
    main()
