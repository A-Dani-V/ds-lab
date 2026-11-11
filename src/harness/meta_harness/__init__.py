"""Meta-Harness: search over harness code with a coding agent as the proposer (Lee et al., arXiv 2603.28052).

A *candidate* is one Python file that answers an exam through a fixed interface (:mod:`.runtime`). The search
(:mod:`.search`) keeps every candidate's code, answers, traces and grades in an archive folder; each iteration an
external proposer command reads that archive and writes new candidates, which are checked (:mod:`.sandbox`),
answered by the student model and graded with the v2 rules (:mod:`.evaluate`). At the end the best candidates are
compared on held-out exams.

Exam splits (:mod:`.splits`): the exams with drafted rubrics are divided into a *search* set, whose traces the
proposer reads, and a *validation* set used only to pick the winner; the exams with official rubrics are the *test*
set, run once at the end and never shown to the proposer.
"""
