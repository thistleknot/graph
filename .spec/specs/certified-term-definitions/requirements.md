---
description: "Add human-certified term definitions from the auto-ontology store to the final answer prompt, off by default"
import: []
---

<!-- Spec: operator decision 2026-12-01 ("2": persistence plus one read-only call in section_graphrag.py), after the NVIDIA auto-ontology evaluation (.tmp/plan.md, CURRENT section). Governs src/section_graphrag.py guard G27. -->

## Certified term definitions in the answer

Requirements layer (observable behavior). A human certifies a term's description in the auto-ontology service. When a question uses that term and the stage is switched on, the answer prompt carries the certified meaning. Graph construction does not change.

- R1 WHERE certified term definitions are enabled for a request (`certified_terms`, default off), WHEN the question contains a stored term's name or one of its synonyms as a whole word or phrase, ignoring case, the system shall add that term's certified description to the final answer prompt in a block labelled as human-certified.
- R2 WHERE the stage is off, or no certified term matches the question, the final answer prompt shall be byte-identical to the prompt built without this feature.
- R3 The system shall add at most 5 matched terms to one prompt, taking the longest matched name first and breaking ties by name, so the same question always yields the same block.
- R4 The system shall use only terms whose description is certified; a term with an uncertified description shall never reach a prompt.
- R5 IF the stage is on and the store cannot be read (no connection string, refused connection, missing table), THEN the request shall fail with one error that names the certified-term store and carries the cause (over HTTP, a 503); the system shall not skip the block silently.
- R6 The system shall read the store through a read-only session and shall write to neither the store nor any graph table (`sect_*`, `paper_title`, `graph_run`, AGE).
- R7 The system shall return the matched terms (store id and name) in the result, so every injected definition traces to its store row.
- R8 WHEN a human certifies a term description through the auto-ontology service, the certified description shall persist in the `auto_ontology` database, keyed by term id, across service restarts and across graph rebuilds; it carries no build id and no community id.
- R9 The system shall keep graph construction untouched: no certified term and no LLM takes part in chunking, edge formation, or community assignment.
- R10 With the stage off, `answer` and `agent_answer` shall behave as before this feature, and the existing tests shall pass unchanged.
- R11 WHERE a client sends `certified_terms: true` to `/agent`, the API shall pass it to `agent_answer` and include the matched store ids and names in its report as `certified_terms`; WHERE the field is absent, the request, the call, and the report shall be unchanged from before this feature.
- R12 The Open WebUI Function shall send its `certified_terms` valve (default false) on every `/agent` request.

## Out of scope

- Carrying community labels forward across rebuilds. `community.cid` is run-local, and this feature stores terms by id and name, not by community.
- Matching by embedding, and any model call in the matching step.
- The human reviewing interface. Certification uses the auto-ontology service's own API.
- Turning the stage on by default.
- Answer quality with the stage on. NOT TESTED: it needs a certified domain term and a live model run.

## Acceptance

- R1-R4: unit tests with at least three varied inputs per behavior (name, synonym, phrase, word boundary such as "agent" against "reagent", case, cap and order, uncertified excluded).
- R2, R10: the prompt built with the stage off or no match equals the prompt built by the pre-feature function, and the existing suite passes.
- R5: a missing connection string and an unreachable store each raise one error naming the certified-term store.
- R11, R12: the request model defaults the field to false and accepts true; the endpoint forwards it and returns the matched rows only when sent; the Function's payload carries the valve, false by default.
- R6, R8: a certification through the service's API is read back through the read-only role, the service restart keeps it, and the row counts of the graph tables are unchanged before and after.
