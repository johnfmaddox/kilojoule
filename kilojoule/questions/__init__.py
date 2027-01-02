"""Conceptual questions: written once in Markdown, scored automatically where they can be

::

    kilojoule questions new "Convection concepts.md"       a starter, with one of each type
    kilojoule questions check "Convection concepts.md"     what's in it, and what's wrong
    kilojoule questions student "Convection concepts.md"   what students get
    kilojoule questions key "Convection concepts.md"       the answer key
    kilojoule questions responses "Convection concepts.md" an empty response file
    kilojoule questions score "Convection concepts.md" Responses.csv

The types are ``choice``, ``select``, ``blank``, ``table``, ``match``,
``short``, ``essay`` and ``draw``. See docs/questions.md for the format.
"""

from ._read import TYPES, Question, QuestionError, QuestionSet, read_questions
from ._score import (
    Mark,
    Scores,
    ToReview,
    read_responses,
    read_review,
    score,
    score_file,
    score_question,
    write_responses,
)
from ._write import write_key, write_student

__all__ = ["TYPES", "Question", "QuestionError", "QuestionSet", "read_questions", "Mark", "Scores", "ToReview",
           "read_responses", "read_review", "score", "score_file", "score_question", "write_responses", "write_key",
           "write_student"]
