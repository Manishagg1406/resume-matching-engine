"""
Redrob AI Campus Hackathon — Resume Matching Engine
Author: Manish Aggarwal
"""

import math


RESUMES = {
    "Arjun Sharma":    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
    "Priya Nair":      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
    "Rahul Gupta":     "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
    "Sneha Patel":     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
    "Vikram Singh":    "C++, Algoritms, Data Structure, competitive programming, python",
    "Ananya Krishnan": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
    "Karan Mehta":     "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
    "Deepika Rao":     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
    "Aditya Kumar":    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
    "Meera Iyer":      "python, R, statistics, ML, regression, clustering, Power-BI",
}

JDS = {
    "JD1": ["python", "machine_learning", "deep_learning", "tensorflow", "pytorch",
            "sql", "data_visualization", "nlp", "bert", "feature_engineering", "statistics"],
    "JD2": ["java", "spring_boot", "mysql", "postgresql", "microservices",
            "docker", "kubernetes", "rest_api", "ci_cd", "redis"],
    "JD3": ["javascript", "react", "vue", "typescript", "rest_api", "html_css",
            "nodejs", "graphql", "redux", "jest", "aws"],
}

JD_LABELS = {
    "JD1": "Kakao (ML Engineer)",
    "JD2": "Naver (Backend Engineer)",
    "JD3": "Line (Frontend Engineer)",
}

SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css",
    "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# Multi-word / special-char keys checked first to avoid partial mismatches
MULTI_WORD_KEYS = sorted(
    [k for k in SKILL_ALIASES if " " in k or "/" in k],
    key=lambda x: -len(x)
)


# Normalize and deduplicate
def normalize_skills(raw: str) -> list:
    tokens = [t.strip().lower() for t in raw.split(",")]
    result = []
    for token in tokens:
        matched = False
        for key in MULTI_WORD_KEYS:
            if key in token:
                result.append(SKILL_ALIASES[key])
                matched = True
                break
        if not matched:
            if token in SKILL_ALIASES:
                result.append(SKILL_ALIASES[token])
    seen, deduped = set(), []
    for s in result:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


normalized = {name: normalize_skills(raw) for name, raw in RESUMES.items()}


# Shared vocabulary built from resume skills only, sorted alphabetically
all_skills = set()
for skills in normalized.values():
    all_skills.update(skills)

VOCAB = sorted(all_skills)
VOCAB_IDX = {s: i for i, s in enumerate(VOCAB)}
V = len(VOCAB)
N = 10


# Document frequency: count how many resumes contain each skill
df = {skill: 0 for skill in VOCAB}
for skills in normalized.values():
    for s in skills:
        df[s] += 1

# IDF = ln(10 / df) — natural log, no smoothing
idf = {skill: math.log(N / df[skill]) for skill in VOCAB}


# TF-IDF vector for a resume — TF = 1/N since each skill appears exactly once after dedup
def build_tfidf(skills: list) -> list:
    n = len(skills)
    vec = [0.0] * V
    for s in skills:
        vec[VOCAB_IDX[s]] = (1 / n) * idf[s]
    return vec


tfidf_vectors = {name: build_tfidf(skills) for name, skills in normalized.items()}


# Binary vector for a JD — 1 if skill exists in shared vocabulary, 0 otherwise
def build_jd_vector(jd_skills: list) -> list:
    vec = [0.0] * V
    for s in jd_skills:
        if s in VOCAB_IDX:
            vec[VOCAB_IDX[s]] = 1.0
    return vec


jd_vectors = {jd: build_jd_vector(skills) for jd, skills in JDS.items()}


# Cosine similarity between resume TF-IDF vector and JD binary vector
def cosine_similarity(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# Rank all candidates per JD, pick top 3; ties broken alphabetically
print("=" * 55)
print("  RESUME MATCHING ENGINE — RESULTS")
print("=" * 55)

for jd_name, jd_vec in jd_vectors.items():
    scores = [
        (name, cosine_similarity(tfidf_vectors[name], jd_vec))
        for name in tfidf_vectors
    ]
    scores.sort(key=lambda x: (-x[1], x[0]))
    top3 = scores[:3]

    print(f"\n{jd_name} — {JD_LABELS[jd_name]}")
    print(", ".join(f"{n}({s:.2f})" for n, s in top3))
