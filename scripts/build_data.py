"""Build the committed data files from public sources. Needs network access.

SQuAD 2.0 dev (CC BY-SA 4.0)  -> corpus.jsonl, qa_300.jsonl, retrieval_2000.jsonl
EVOUNA (Apache-2.0)           -> human_labels_600.jsonl
"""

import json
import random
import urllib.request
from pathlib import Path

SQUAD = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
EVOUNA = "https://raw.githubusercontent.com/wangcunxiang/QA-Eval/main/EVOUNA/{}.json"
OUT = Path("data")


def fetch(url):
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(name, len(rows))


def squad():
    corpus, answerable, unanswerable = [], [], []
    for article in fetch(SQUAD)["data"]:
        for i, paragraph in enumerate(article["paragraphs"]):
            doc = f"{article['title']}#{i}"
            corpus.append({"id": doc, "text": paragraph["context"]})
            for qa in paragraph["qas"]:
                golds = sorted({a["text"] for a in qa["answers"]})
                case = {"id": qa["id"], "question": qa["question"].strip(),
                        "answers": golds, "gold_doc": doc}
                (unanswerable if qa["is_impossible"] else answerable).append(case)
    rng = random.Random(7)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    mixed = answerable[:200] + unanswerable[:100]
    rng.shuffle(mixed)
    write("corpus.jsonl", corpus)
    write("qa_300.jsonl", mixed)
    write("retrieval_2000.jsonl", answerable[200:2200])


def human_labels():
    """600 answers from five QA systems, each marked right or wrong by people."""
    rows = []
    for source in ("NQ", "TQ"):
        for i, item in enumerate(fetch(EVOUNA.format(source))):
            if item["improper"]:
                continue
            for system in ("fid", "gpt35", "chatgpt", "gpt4", "newbing"):
                label = item.get(f"judge_{system}")
                if isinstance(label, bool) and item[f"answer_{system}"]:
                    rows.append({"id": f"{source}-{i}-{system}", "question": item["question"],
                                 "golds": item["golden_answer"].split("/"),
                                 "answer": item[f"answer_{system}"], "human": label})
    write("human_labels_600.jsonl", random.Random(7).sample(rows, 600))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    squad()
    human_labels()
