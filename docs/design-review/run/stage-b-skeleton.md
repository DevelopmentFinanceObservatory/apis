# Stage B skeleton: shared ids

The coordinator fixed these ids so that the needs document and the problem register can be written in parallel and cite each other. Writers may refine wording, split an entry (N-03a, N-03b) or propose an addition at the end of a list. Writers do not renumber.

## Actors

- **Visitor**: a person on the DFO website (journalist, policy analyst, campaigner, ministry or donor official) who asks a question, checks the interpretation, reads a chart, shares or downloads.
- **Agent**: an LLM agent and the person behind it, reaching DFO through the MCP server or the website's Studio.
- **Analyst**: a person working in Python or R (notebook, script) who wants a dataframe they can trust and reproduce.
- **Developer**: a person building an application or integration on the HTTP API or the TypeScript SDK. First-party today, possibly third-party later.
- **Data engineer**: a person at ONE or a partner who models data into the graph and checks definitions against the model.
- **Operator**: a person who deploys, observes and scales the system.
- **Maintainer**: a person who changes the system.

## Jobs (needs)

Each need states what the actor is trying to get done, without reference to today's routes or to how today's clients call them.

- **N-01 Ask.** Turn a plain-language question into the right, precise data definition, and show an interpretation the actor can check before trusting any number.
- **N-02 Refine.** Choose among candidates and narrow or widen an answer (places, years, units, measures) without restating the whole question.
- **N-03 Get the data.** Obtain the data for a definition as a table in the actor's own tool, or as a file (CSV, Parquet, Excel), with units, labels and metadata attached.
- **N-04 Get it again.** Fetch the same data later by a stable id, know whether it changed, and address a past version exactly.
- **N-05 Discover.** Find out what data exists: sources, indicators, coverage by place and year, and examples of questions that work.
- **N-06 Look up.** Resolve names to stable identifiers (countries, donors, groups, indicators, codes), describe them and list their members.
- **N-07 Compute.** Derive rankings, totals, shares, growth and comparisons from data without doing arithmetic by hand, with the derivation stated.
- **N-08 Show.** Turn a result into a chart or table, save it, share it by link, embed it, and edit it later without losing someone else's change.
- **N-09 Trust and cite.** See where every number comes from (source, vintage, licence, method), cite it, and get a refusal that says why and what to try when the system cannot answer.
- **N-10 Work as an agent.** Do all of the above within a token budget, in few calls, with self-describing next steps, stable ids to cite, and guidance on how to use the system.
- **N-11 Integrate.** Build on a typed, documented, versioned contract with predictable errors, keys and quotas, and a stated policy for change.
- **N-12 Model and validate.** Read the graph's model and check candidate definitions against it before publishing data.
- **N-13 Operate.** Deploy, observe and scale: follow one request across every hop, know when the service is ready, control load and cost.
- **N-14 Change.** Add a source, a rule, a field or a route in one place, with a test that fails when the change is wrong, and ship it without coordinating several repositories.

## Quality-attribute scenarios

Six-part form in the needs document: source, stimulus, artefact, environment, response, measure. Each also carries the current measured value where the evidence has one, a proposed target, and a rank for the owner to confirm.

- **Q-01 Interactive answer.** A visitor or agent asks a question; time to first useful output and to the complete answer.
- **Q-02 Small data, one step.** A client holding a definition gets the data for a small table; round trips and time.
- **Q-03 Large data.** A client asks for a large table; the work runs outside the request, reports progress, survives an instance restart, can be cancelled, and repeats are free.
- **Q-04 Cacheable reads.** A repeated read of an immutable version is served from a shared cache; reads never write.
- **Q-05 Reproducible identity.** The same request yields the same id and the same content version across time, instances and data releases, or says what changed.
- **Q-06 Contract evolution.** A field is added or a route retired; consumers are not broken, the change is described once, and clients regenerate.
- **Q-07 Learnability.** A new developer or agent reaches first data; concepts to learn, calls to make, and whether the documentation matches the routes.
- **Q-08 Actionable errors.** Any failure tells a program whether to retry, fix the request or stop, in one vocabulary on every surface and in every delivery mode.
- **Q-09 Overload.** Demand exceeds capacity; the system sheds load fairly with one policy and tells the client when to return.
- **Q-10 Modifiability.** A maintainer changes one rule; the number of places to edit, and whether module boundaries are enforced by a tool.
- **Q-11 Correctness assurance.** A change that breaks a domain rule fails a test before merge.
- **Q-12 Operability.** An operator traces one request across gateway, service and worker, and reads readiness and configuration errors at start-up.
- **Q-13 Identity and writes.** A writable resource has an owner, one authentication model covers every surface, and concurrent edits cannot be lost silently.
- **Q-14 Cost per answer.** LLM calls and compute per question and per build.
- **Q-15 Agent efficiency.** One agent task; API calls behind one tool call and tokens per response.

## Reserved id ranges

- Invariants `I-01` to `I-67` and wire rules `IW-01` to `IW-10`, and constraints `K-01` to `K-26`, are defined in `evidence/A16-rationale-invariants.md`. Reuse those ids.
- Problems (root causes) `P-01` onwards and patterns worth keeping `G-01` onwards are assigned by the problem-register writer.
