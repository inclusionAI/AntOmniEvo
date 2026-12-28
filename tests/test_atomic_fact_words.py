"""The word-bag shortcut must compare words, not letters."""

import pytest


@pytest.fixture(params=["atomic_fact", "atomic_fact_evaluator"])
def atomic_fact(request):
    return pytest.importorskip(f"antomnievo.evaluator.rag.{request.param}")


@pytest.mark.parametrize(
    ("truth", "answer"),
    [
        ("Москва", "Столица Франции находится на реке Сене, это известный город и вокзал"),
        ("القاهرة", "العاصمة هي مدينة الرياض وهي أكبر مدن المملكة ويقصدها الزوار"),
        ("Zoë", "zo with ë"),
    ],
)
def test_wrong_answer_with_the_same_letters_is_not_a_match(atomic_fact, truth, answer):
    assert atomic_fact.AtomicFact(llm=object())._string_judge(truth, answer) is None


@pytest.mark.parametrize(
    ("truth", "answer"),
    [
        ("Москва", "Это Москва."),
        ("القاهرة", "العاصمة هي القاهرة"),
        ("Paris", "The capital is Paris."),
        ("北京", "首都是北京。"),
    ],
)
def test_right_answer_is_a_match(atomic_fact, truth, answer):
    assert atomic_fact.AtomicFact(llm=object())._string_judge(truth, answer).score == 1.0


def test_english_and_chinese_tokens_are_unchanged(atomic_fact):
    assert atomic_fact._segment("GPT4在2023, snake_case 3.5%") == [
        "GPT4", "在", "2023", ",", "snake", "_", "case", "3", ".", "5", "%",
    ]
