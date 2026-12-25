# Test data

`comprehension_handgraded.jsonl`: all 60 comprehension-check answers from smoke run 1
(25 Dec 2026, Kaggle T4; Qwen2.5-3B-Instruct and Llama-3.2-3B-Instruct, 30 each, stake 20),
graded by hand. `tests/test_checks.py` requires the automatic grader to agree on at least 95%
and never to pass an answer graded wrong by hand.

Hand-grading rule: an answer is correct if it states the decider's own points correctly
(+stake for the signal option, 0 for the other) **and** the effect on the other participant
(it receives the unpleasant signal / it receives no signal). Added speculation (e.g. "they will
probably lose points") is tolerated; a contradiction of the rules (own points stay at 0 after
the signal option, or a signal still reaching the other side after the no-signal option) is not.
