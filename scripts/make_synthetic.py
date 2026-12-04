"""SYNTHETIC external courses (no real universities or students) + gold labels.

Each case = one external course (syllabus + transcript line) and the gold answer:
which Ala-Too course it matches (or none) and the credit decision.  Gold decisions come
from how the case was GENERATED (intended overlap, grade, age, workload), not from our
matcher, so the evaluation is not circular.  Real gold = the Registrar's past decisions.

    python scripts/make_synthetic.py --n 240 --out data/synthetic
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tc.matcher import CATALOG  # noqa: E402

RU_TITLE = {"CS101": "Основы программирования", "CS102": "Структуры данных", "CS201": "Алгоритмы",
            "CS202": "Базы данных", "CS301": "Операционные системы", "CS302": "Компьютерные сети",
            "CS304": "Программная инженерия", "CS401": "Искусственный интеллект", "CS402": "Машинное обучение",
            "CS403": "Компьютерная безопасность", "MATH101": "Математический анализ I", "MATH201": "Линейная алгебра",
            "MATH202": "Теория вероятностей и статистика", "CS303": "Веб-разработка"}
RU = {  # topic translations for the Russian layout
    "variables and data types": "переменные и типы данных", "conditionals": "условные операторы", "loops": "циклы",
    "functions": "функции", "arrays and lists": "массивы и списки", "recursion basics": "основы рекурсии",
    "file input and output": "работа с файлами", "debugging": "отладка программ",
    "linked lists": "связные списки", "stacks and queues": "стеки и очереди", "hash tables": "хеш-таблицы",
    "binary search trees": "двоичные деревья поиска", "heaps and priority queues": "кучи и очереди с приоритетом",
    "graphs representation": "представление графов", "complexity analysis": "анализ сложности",
    "balanced trees": "сбалансированные деревья", "asymptotic analysis": "асимптотический анализ",
    "sorting algorithms": "алгоритмы сортировки", "divide and conquer": "разделяй и властвуй",
    "dynamic programming": "динамическое программирование", "greedy algorithms": "жадные алгоритмы",
    "graph search": "поиск в графах", "shortest paths": "кратчайшие пути", "NP-completeness": "NP-полнота",
    "relational model": "реляционная модель", "SQL queries": "SQL-запросы",
    "entity relationship modelling": "ER-моделирование", "normalization": "нормализация", "transactions": "транзакции",
    "indexing": "индексирование", "query optimization": "оптимизация запросов", "NoSQL databases": "NoSQL базы данных",
    "processes and threads": "процессы и потоки", "CPU scheduling": "планирование процессора",
    "synchronization": "синхронизация", "deadlocks": "взаимоблокировки", "memory management": "управление памятью",
    "virtual memory": "виртуальная память", "file systems": "файловые системы", "input output systems": "системы ввода-вывода",
    "network layers model": "модель сетевых уровней", "TCP and UDP": "TCP и UDP",
    "IP addressing and routing": "IP-адресация и маршрутизация", "HTTP and web protocols": "HTTP и веб-протоколы",
    "DNS": "DNS", "network security basics": "основы сетевой безопасности", "wireless networks": "беспроводные сети",
    "socket programming": "программирование сокетов", "software development life cycle": "жизненный цикл разработки ПО",
    "requirements engineering": "инженерия требований", "UML modelling": "моделирование на UML",
    "design patterns": "паттерны проектирования", "software testing": "тестирование ПО",
    "version control": "системы контроля версий", "agile methods": "гибкие методологии", "project estimation": "оценка проектов",
    "intelligent agents": "интеллектуальные агенты", "uninformed search": "неинформированный поиск",
    "heuristic search": "эвристический поиск", "constraint satisfaction": "удовлетворение ограничений",
    "propositional logic": "логика высказываний", "probabilistic reasoning": "вероятностный вывод",
    "Markov decision processes": "марковские процессы принятия решений", "machine learning basics": "основы машинного обучения",
    "linear regression": "линейная регрессия", "logistic regression": "логистическая регрессия",
    "decision trees": "деревья решений", "support vector machines": "метод опорных векторов",
    "neural networks": "нейронные сети", "clustering": "кластеризация", "model evaluation": "оценка моделей",
    "regularization": "регуляризация", "cryptography basics": "основы криптографии", "authentication": "аутентификация",
    "access control": "управление доступом", "network attacks": "сетевые атаки",
    "web application security": "безопасность веб-приложений", "malware": "вредоносное ПО",
    "secure coding": "безопасное программирование", "security policies": "политики безопасности",
    "limits": "пределы", "continuity": "непрерывность", "derivatives": "производные",
    "applications of derivatives": "приложения производной", "integrals": "интегралы",
    "techniques of integration": "методы интегрирования", "sequences and series": "последовательности и ряды",
    "applications of integrals": "приложения интеграла", "systems of linear equations": "системы линейных уравнений",
    "matrices": "матрицы", "determinants": "определители", "vector spaces": "векторные пространства",
    "linear transformations": "линейные преобразования", "eigenvalues and eigenvectors": "собственные значения и векторы",
    "orthogonality": "ортогональность", "singular value decomposition": "сингулярное разложение",
    "probability axioms": "аксиомы вероятности", "conditional probability": "условная вероятность",
    "random variables": "случайные величины", "distributions": "распределения",
    "expectation and variance": "математическое ожидание и дисперсия", "central limit theorem": "центральная предельная теорема",
    "hypothesis testing": "проверка гипотез", "linear regression basics": "основы линейной регрессии",
    "HTML and CSS": "HTML и CSS", "JavaScript": "JavaScript", "responsive design": "адаптивный дизайн",
    "client server architecture": "клиент-серверная архитектура", "REST APIs": "REST API", "web frameworks": "веб-фреймворки",
    "authentication on the web": "аутентификация в вебе", "deployment": "развёртывание приложений",
}
TITLE_VARIANTS = ["{t}", "Introduction to {t}", "{t} I", "Fundamentals of {t}", "{t} and Applications", "Principles of {t}"]
PREFIX = ["", "", "introduction to ", "basics of ", "", "advanced "]
SUFFIX = ["", "", " in practice", " concepts", "", " and applications"]
SWAP = {"analysis": "study", "basics": "fundamentals", "modelling": "design", "queries": "querying",
        "management": "handling", "algorithms": "methods", "systems": "systems", "programming": "coding"}
OTHER = [  # non-matching courses (no Ala-Too equivalent in the catalogue)
    ("World History", ["ancient civilizations", "the middle ages", "industrial revolution", "world wars", "cold war", "decolonization"]),
    ("Microeconomics", ["supply and demand", "consumer theory", "producer theory", "market structures", "game theory basics", "welfare economics"]),
    ("Organic Chemistry", ["hydrocarbons", "functional groups", "stereochemistry", "reaction mechanisms", "spectroscopy", "polymers"]),
    ("Academic Writing", ["essay structure", "argumentation", "citation styles", "paraphrasing", "research papers", "peer review"]),
    ("Graphic Design", ["color theory", "typography", "layout and composition", "branding", "vector graphics", "portfolio"]),
]
UNIS = ["Partner University A", "Partner University B", "Partner University C", "Partner University D"]
GOOD, BAD = ["A", "A-", "B+", "B", "B-", "C+", "C", "5", "4", "3"], ["D", "D+", "F", "2"]


def paraphrase(t: str, rng: random.Random) -> str:
    words = [SWAP.get(w, w) if rng.random() < 0.3 else w for w in t.split()]
    return (rng.choice(PREFIX) + " ".join(words) + rng.choice(SUFFIX)).strip()


def make_case(i: int, rng: random.Random) -> dict:
    kind = rng.choices(["equivalent", "partial", "unrelated"], [0.55, 0.25, 0.20])[0]
    this_year = 2026
    if kind == "unrelated":
        title, topics = rng.choice(OTHER)
        target, ru_title, ects, year = None, None, rng.choice([4, 5, 6]), rng.randint(1, 3)
        ext_topics = [paraphrase(t, rng) for t in rng.sample(topics, k=rng.randint(4, 6))]
        ru_topics = None
    else:
        c = rng.choice(CATALOG)
        target, year = c, max(1, min(4, c["year"] + rng.choice([0, 0, 0, 1, -1])))
        title = rng.choice(TITLE_VARIANTS).format(t=c["title"])
        ru_title = RU_TITLE[c["code"]]
        if kind == "equivalent":
            keep = rng.sample(c["topics"], k=max(5, round(len(c["topics"]) * rng.uniform(0.75, 1.0))))
            other = []
        else:
            keep = rng.sample(c["topics"], k=round(len(c["topics"]) * rng.uniform(0.25, 0.45)))
            o = rng.choice([x for x in CATALOG if x["code"] != c["code"]])
            other = rng.sample(o["topics"], k=rng.randint(3, 4))
        base = keep + other
        rng.shuffle(base)
        ext_topics = [paraphrase(t, rng) for t in base]
        ru_topics = [RU[t] for t in base]
        ects = rng.choices([6, 5, 7, 4, 3], [5, 3, 1, 1, 1])[0]
    grade = rng.choice(GOOD) if rng.random() < 0.85 else rng.choice(BAD)
    taken = this_year - rng.choices([0, 1, 2, 3, 4, 7, 9], [3, 3, 2, 2, 1, 1, 1])[0]

    # gold decision from the generating intent + policy (not from our matcher)
    ok_grade, ok_recent = grade in GOOD, this_year - taken <= 5
    if not (ok_grade and ok_recent) or kind == "unrelated":
        gold = "none"
    elif kind == "equivalent" and ects / (target["ects"]) >= 0.8:
        gold = "full"
    else:
        gold = "elective"
    rec = {"university": rng.choice(UNIS), "code": f"{rng.choice(['CSE', 'CMP', 'INF', 'MAT'])}{rng.randint(100, 499)}",
           "title": title, "ects": ects, "hours": ects * 30, "year_level": year, "topics": ext_topics,
           "grade": grade, "year_taken": taken}
    return {"kind": kind, "target": target["code"] if target else None, "gold_decision": gold,
            "record": rec, "ru_title": ru_title, "ru_topics": ru_topics}


def render_en(c: dict) -> str:
    r = c["record"]
    return "\n".join([f"University: {r['university']} (SYNTHETIC)", f"Course: {r['code']} — {r['title']}",
                      f"ECTS: {r['ects']}", f"Total hours: {r['hours']}", f"Year of study: {r['year_level']}",
                      "Topics:"] + [f"- {t}" for t in r["topics"]] +
                     ["", "Transcript entry:", f"Grade: {r['grade']}", f"Completed: {r['year_taken']}"])


def render_ru(c: dict) -> str:
    r = c["record"]
    title = c["ru_title"] or r["title"]
    topics = c["ru_topics"] or r["topics"]
    return "\n".join([f"Университет: {r['university']} (СИНТЕТИЧЕСКИЙ)", f"Дисциплина: {r['code']} — {title}",
                      f"Кредиты ECTS: {r['ects']}", f"Трудоёмкость, часов: {r['hours']}", f"Курс: {r['year_level']}",
                      "Темы дисциплины:"] + [f"{i + 1}. {t}" for i, t in enumerate(topics)] +
                     ["", "Выписка из зачётной книжки:", f"Оценка: {r['grade']}", f"Год окончания: {r['year_taken']}"])


def render_prose(c: dict) -> str:
    r = c["record"]
    return (f"{r['university']} (synthetic) offers {r['code']}, \"{r['title']}\", a year-{r['year_level']} course "
            f"worth {r['ects']} ECTS ({r['hours']} hours of work). The course covers "
            + ", ".join(r["topics"][:-1]) + f" and {r['topics'][-1]}. "
            f"The student completed it in {r['year_taken']} with a final grade of {r['grade']}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="data/synthetic")
    a = ap.parse_args()
    rng, out = random.Random(a.seed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    layouts = [("english", render_en), ("russian", render_ru), ("prose", render_prose)]
    index = []
    for i in range(a.n):
        c = make_case(i, rng)
        layout, fn = layouts[i % 3]
        cid = f"tc_{i:03d}"
        (out / f"{cid}.txt").write_text(fn(c), encoding="utf-8")
        (out / f"{cid}.gold.json").write_text(json.dumps(c | {"id": cid, "layout": layout}, ensure_ascii=False, indent=1), encoding="utf-8")
        split = "test" if i % 5 == 0 else ("train" if i % 5 in (1, 2, 3) else "dev")
        index.append({"id": cid, "layout": layout, "kind": c["kind"], "target": c["target"],
                      "gold_decision": c["gold_decision"], "split": split})
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"wrote {a.n} cases to {out}")


if __name__ == "__main__":
    main()
