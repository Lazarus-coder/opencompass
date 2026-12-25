"""Replay OpenCompass PR #2868 with Python 3.9+ and NumPy, without inference.

Run from a trusted OpenCompass checkout at 359f6bf5 or 5682038d.
Cache the data once and reuse the same file on both revisions.

    rev=5a1a52214521590b075f545b76a4f5ce666345e3
    repo=https://raw.githubusercontent.com/lupantech/PromptPG
    curl -fsSL "$repo/$rev/data/tabmwp/problems_test.json" -o /tmp/test.json
    python /path/to/reproduce_tabmwp.py /tmp/test.json

To score saved outputs, pass the result files after --runs. For example,
from a PromptPG checkout at the same revision, use results/gpt3/*.json and
results/gpt3_rl/*.json. Only raw outputs and the original gold data are used.

Gold errors use TabMWP normalization. All-choice errors compare each extracted
option to the exact option supplied, including distractors with the original
solution left intact. The free-text digest should match across revisions.
"""

import argparse
import ast
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('data',
                    type=Path,
                    help='Pinned PromptPG problems_test.json')
parser.add_argument('--runs',
                    type=Path,
                    nargs='+',
                    help='PromptPG result files')
args = parser.parse_args()
raw = args.data.read_bytes()
expected = 'c47607dad36477725087cb4e5317fe1e89a69dfed404eca430673bda36fda45c'
if hashlib.sha256(raw).hexdigest() != expected:
    parser.error('Unexpected dataset SHA-256. Download the pinned file above.')

# Follow the existing extractor test to avoid importing the entire framework.
source = Path('opencompass/datasets/tabmwp.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
names = {'extract_prediction', 'score_string_similarity', 'normalize_answer'}
tree.body = [
    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
]
scope = {'np': np, 'random': random, 're': re}
exec(compile(tree, str(source), 'exec'),
     scope)  # noqa: S102 - trusted local checkout
extract = scope['extract_prediction']
normalize = scope['normalize_answer']

formats = {
    'Parenthesized label': 'The answer is ({letter}).',
    'Option text': 'The answer is {answer}.',
    'answer_and_solution':
    'Answer: The answer is {answer}. BECAUSE: {solution}',
    'solution_and_answer': 'Answer: {solution} The answer is {answer}.',
    'Plain label': 'The answer is {letter}.',
    'Comma after label': '{letter}, because I counted the rows.',
    'Hyphen after label': '{letter}- The correct option.',
    'Introductory prose': 'By count, the answer is ({letter}).',
}
gold_errors = dict.fromkeys(formats, 0)
choice_errors = dict.fromkeys(formats, 0)
free = []
questions = choices = 0
rows = json.loads(raw)
for row in rows.values():
    options, gold, unit = row['choices'], row['answer'], row['unit']
    solution = row['solution'].replace('\n', '\\n')
    if not options:
        controls = [
            gold,
            f"Answer: The answer is {gold}.",
            f"Answer: The answer is {gold}. BECAUSE: {solution}",
            f"Answer: {solution} The answer is {gold}.",
        ]
        free.append([extract(text) for text in controls])
        continue

    assert options.count(gold) == 1
    questions += 1
    reference = normalize(gold, unit).lower()
    for index, answer in enumerate(options):
        choices += 1
        letter = 'ABCDEFGH'[index]
        for name, template in formats.items():
            text = template.format(letter=letter,
                                   answer=answer,
                                   solution=solution)
            result = extract(text, options)
            choice_errors[name] += result != answer
            if answer == gold:
                gold_errors[name] += normalize(result,
                                               unit).lower() != reference

assert (questions, choices, len(free)) == (1992, 5677, 5694)
print('Format'.ljust(22),
      f"Gold errors / {questions}    All-choice errors / {choices}")
for name in formats:
    print(name.ljust(22), gold_errors[name], choice_errors[name], sep='     ')
digest = hashlib.sha256(json.dumps(free).encode()).hexdigest()
print(f"Free text ({len(free)} rows × 4 forms) SHA-256", digest)
ref = '6f1141a34274ffc5f9befe04c18c5fd288b6593d8d81a965aafcdacd9df65eed'
assert digest == ref

for path in args.runs or []:
    results = json.loads(path.read_bytes())['results']
    assert results.keys() == rows.keys()
    correct = 0
    for key, row in rows.items():
        options = row['choices']
        if not options:
            continue
        assert results[key]['answer'] == row['answer']
        output = results[key]['output']
        prediction = extract(output, options)
        unit = row['unit']
        correct += (normalize(prediction,
                              unit).lower() == normalize(row['answer'],
                                                         unit).lower())
    print(path, 'correct on multiple-choice rows', correct, '/', questions)
