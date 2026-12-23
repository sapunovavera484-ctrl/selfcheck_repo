"""Проверка ответов студента и выявление проблемных тем."""


def grade(tasks, answers):
    """answers: список индексов выбранных вариантов (None – без ответа)."""
    details, weak = [], {}
    for i, t in enumerate(tasks):
        a = answers[i] if i < len(answers) else None
        ok = a == t["answer"]
        details.append({"n": i + 1, "topic": t["topic"], "correct": ok,
                        "chosen": a, "right": t["answer"], "explanation": t["explanation"]})
        if not ok:
            weak[t["topic"]] = weak.get(t["topic"], 0) + 1
    correct = sum(d["correct"] for d in details)
    return {"correct": correct, "total": len(tasks),
            "percent": round(100 * correct / len(tasks), 1) if tasks else 0.0,
            "details": details, "weak_topics": sorted(weak, key=lambda k: -weak[k])}
