# SentinelAI — Learning Guide

A study companion for the whole project: what each part does, why it was built that way, the ML/AI
concepts behind it, and how to explain it in an interview. Read it top to bottom once, then use the
file map (section 18) to jump into the code.

---

## 1. The system in one picture

```
               ┌──────────────── Streamlit UI (ui/app.py, :8501) ────────────────┐
               │ alert queue · score charts · investigation view · model metrics │
               └───────────────────────────────┬─────────────────────────────────┘
                                               │ HTTP/JSON only
┌──────────────────────────────── FastAPI (api/main.py, :8000) ───────────────────────────────┐
│ POST /detect      flows ─► Detector (PyTorch autoencoder) ─► score > threshold? ─► SQLite   │
│ POST /simulate    demo: replays held-out NSL-KDD flows through /detect                      │
│ POST /alerts/{id}/investigate ─► LangGraph workflow:                                        │
│      build_context ─► plan_queries (LLM) ─► retrieve (ATT&CK RAG) ─► analyze (LLM)          │
│                                                    ▲                     │                  │
│                                                    └──── retry ◄── validate ─► finalize     │
│ GET /alerts, /alerts/{id}, /model, /health                                                  │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

**One-sentence pitch:** "An unsupervised autoencoder flags network connections that don't look like
normal traffic, and an LLM agent investigates each alert by retrieving relevant MITRE ATT&CK
techniques and writing a structured, validated report for a SOC analyst."

**Why two stages?** They solve different problems. The detector is cheap and fast (thousands of flows
per second on CPU) but only says "this is weird". The LLM is slow and costs money per call, but can
explain *what* the weirdness might mean. Running the LLM only on alerts is the standard
"cheap filter → expensive analysis" pattern.

---

## 2. Data: NSL-KDD and how it is split

- **NSL-KDD** = cleaned version of KDD'99 (de-duplicated). Each row is one network *connection* with
  41 features + a label + a difficulty score.
  - KDDTrain+: 125,973 rows, 22 attack types. KDDTest+: 22,544 rows, 37 attack types, **17 of which
    never appear in training**, so it measures generalization to new attacks.
- **Feature families**: basic (protocol, service, flag, bytes), content (failed logins, root shell…),
  time-window traffic (connections to the same host/service in the last 2 seconds), host-window
  traffic (last 100 connections to the same destination host).
- **Attack categories**: DoS (floods), Probe (scans), R2L (remote-to-local: password guessing,
  exploits), U2R (user-to-root: privilege escalation).
- **Honest caveat:** the data is from 1998-99 and synthetic. Use it as a well-understood benchmark,
  not as a claim about modern traffic. Say this before an interviewer does.

**Splits (detector/train.py):**
```
KDDTrain+ ──stratified 80/20──► train (fit everything)  /  val (early stopping + threshold)
KDDTest+  ──────────────────► test (only detector/evaluate.py; never used for any decision)
```
**Data leakage** = information from the evaluation data influencing training or design decisions.
The test set was never used to choose the threshold, the architecture or the number of epochs. When
the test results showed a 6.7% false-positive rate (vs the 1% target), the threshold was NOT
re-tuned on the test set: doing so would make the reported numbers meaningless.

---

## 3. Preprocessing (detector/features.py)

| Column type | Transformation | Why |
|---|---|---|
| protocol_type, service, flag | One-hot encoding | Categories have no order; one binary column per value. |
| Heavy-tailed counts (bytes, duration, counters) | `log1p` then min-max | Bytes go up to 1.4e9. Without the log, one huge value squashes every other value to ~0. `log1p(x)=log(1+x)` handles 0. |
| Rates and binary flags | min-max | Already in [0,1]; keeps scale uniform. |
| num_outbound_cmds | dropped | Constant 0 in the data, so no information. |

Result: 41 raw features → **76 numbers** per flow.

**Key decision: fit the preprocessor on benign training flows only.** This is *novelty detection*:
the model should know only "normal". Consequences:
- Benign data lands exactly in [0,1]; attacks can exceed 1 (max 1.63 on test), and being out of range
  is itself a signal.
- Benign traffic uses only 26 of 70 services. A service never seen in benign traffic encodes as an
  all-zero one-hot vector (`handle_unknown="ignore"`), which the autoencoder cannot reconstruct, so
  it gets a high anomaly score for free. 18,146 training attacks use such services.
- It mirrors production: you rarely have labelled attacks, but you have lots of mostly-normal traffic.

---

## 4. The autoencoder (detector/model.py, detector/train.py)

**Concept.** An autoencoder is a neural network trained to output its own input through a narrow
middle layer (the *bottleneck*):
```
76 ─► 64 ─► 32 ─► 8 ─► 32 ─► 64 ─► 76
   encoder        code     decoder
```
The bottleneck (8 numbers) forces the network to learn the *structure* of the data instead of copying
it. Trained only on benign flows, it learns to rebuild normal traffic well. When a flow doesn't fit
that structure, the rebuild is bad. **Reconstruction error = anomaly score.**

- **Loss:** mean squared error (MSE) between input and output.
- **Activations:** ReLU inside; **Sigmoid at the output** because benign inputs are in [0,1].
- **Optimizer:** Adam (adaptive learning rate per weight), lr 1e-3, batch 256.
- **Early stopping:** after each epoch, measure loss on *benign validation* flows; keep the best
  weights; stop after 10 epochs without a >0.1% improvement. The first run with 60 epochs was still
  improving, so the cap was raised; it converged at ~204 epochs (~2.5 min CPU).
- **Why not a supervised classifier?** A classifier only learns the attacks it was shown. The
  autoencoder never saw a labelled attack and still caught **74% of the 17 unseen attack types**,
  slightly *more* than for seen types (71%). That is the argument for anomaly detection.
- **Why CPU?** The dataset is small (54k training rows × 76 features); training takes minutes, and the
  Docker image stays simple and portable.

---

## 5. Threshold and metrics (detector/train.py, detector/evaluate.py)

**Threshold = the 99th percentile of benign validation scores** (`--target-fpr 0.01`). In plain
words: "about 1 false alarm per 100 normal flows, *if* traffic looks like training". It needs no
attack labels, so it also works in production. The alternative, picking the threshold that maximizes
F1 on validation, needs labelled attacks and overfits to the known types.

**Results on KDDTest+ (threshold 0.01705):**

| ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| 0.959 | 0.965 | 0.934 | 0.720 | 0.813 | 0.067 |

How to read them:
- **ROC-AUC (0.959):** probability that a random attack scores higher than a random benign flow.
  Threshold-independent, so it measures the *model*.
- **PR-AUC (0.965):** area under the precision-recall curve; more informative when classes are
  imbalanced.
- **Precision (0.934):** of the alerts raised, 93% were real attacks.
- **Recall (0.720):** of all attacks, 72% raised an alert.
- **FPR (0.067):** of benign flows, 6.7% raised an alert.
- Precision/recall/FPR depend on the threshold, which is an *operations* decision: missed attacks
  vs analyst alert fatigue.

**Why 6.7% FPR instead of 1%? Distribution shift.** 549 of the 652 false positives are
`service=private` flows. They are rare in training benign data (982 flows) but common in test benign
data, with a different protocol mix. Validation came from the same distribution as training, so its
FPR was 1%; the test set doesn't. This is the most important real-world lesson of the project:
thresholds calibrated on past data drift when traffic changes, so production systems re-calibrate.

**Recall by category:** DoS 0.87, Probe 0.88, R2L 0.21, U2R 0.40. R2L and U2R are weak because
those attacks *look normal one connection at a time*: one password guess is an ordinary failed login,
a mailbomb is many ordinary emails. Per-flow anomaly detection fundamentally can't see them. Fixes
would be time-window aggregation (e.g. failed logins per source per minute) or supervised models.

---

## 6. Explaining an alert (detector/detector.py)

For each flow, the squared error of each of the 76 encoded features is computed. One-hot columns are
summed back into their source feature (e.g. all `service_*` columns → `service`) with a 0/1 matrix
multiply, then normalized to shares. The top 5 become `top_features`, e.g.
`{"flag": 0.36, "logged_in": 0.20, ...}`, meaning "36% of the reconstruction error came from the flag".
This is a simple, model-specific attribution (no SHAP needed) and the main input to the investigation.

---

## 7. Turning numbers into evidence (detector/baseline.py, workflow/context.py)

An LLM can't know whether `src_bytes=0` is unusual. So at training time we store the 101 quantiles of
every numeric feature and the frequency of every category over benign traffic (`baseline.json`).
`build_context()` then writes evidence like:

```
- flag = RSTR [25%] (connection status flag ...); 0.2% of benign flows
- dst_host_srv_rerror_rate = 1 [19%] (...REJ errors); ~100th percentile of benign (median 0, p99 1)
```
plus other features outside the benign p1–p99 range. This is deterministic (no LLM), testable, and
**never includes the ground-truth label** (a test asserts it).

---

## 8. RAG over MITRE ATT&CK (rag/)

**RAG (retrieval-augmented generation):** instead of trusting what the LLM memorized, retrieve
relevant documents and put them in the prompt. This gives the LLM current, citable facts, and lets us
*restrict* its answer to real technique IDs.

**Knowledge base (rag/attack_kb.py).** ATT&CK Enterprise v20.1 is a STIX 2.1 JSON bundle: objects
(techniques = `attack-pattern`, mitigations = `course-of-action`, detection strategies…) linked by
`relationship` objects. We keep the 706 active techniques (not revoked or deprecated) and join each with its
mitigations (`mitigates`) and detection strategies (`detects`), cleaning citation markup.

**Indexing (rag/index.py).**
1. One document per technique: header (`T1046 Network Service Discovery`, tactics, platforms) +
   description + detection strategies.
2. **Chunking** with `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap): embedding models
   have a token limit (BGE: 512) and one vector for a very long text blurs its meaning. The header is
   repeated in every chunk so each chunk is self-describing. 706 techniques → 1,290 chunks.
3. **Embeddings:** `BAAI/bge-small-en-v1.5` (384 dimensions, small, strong for retrieval, runs on CPU).
   An embedding maps text to a vector so that similar meanings are close together.
4. **Vector store:** LangChain `InMemoryVectorStore`, saved to JSON (15.8 MB). With 1,290 vectors, brute force
   search is instant; FAISS/Chroma only pay off at hundreds of thousands of vectors. It also avoids
   `langchain-community`, which is being sunset.

**Query time (rag/retriever.py).**
- BGE is trained for *asymmetric* retrieval: the query gets the prefix "Represent this sentence for
  searching relevant passages: ", documents don't. Using the wrong side's format hurts recall.
- Vectors are L2-normalized, so **cosine similarity = dot product**. `rag/manual_retrieval.py` does
  the whole search in numpy (`scores = D @ q`) and shows it gives the *identical* ranking to the
  LangChain store: a vector store is just a matrix multiply and a sort.
- Several chunks can belong to one technique, so results are de-duplicated (best chunk wins).
- `multi_search` unions several queries; a technique keeps its best score.
- `LangChainAttackRetriever` exposes the same thing through LangChain's standard `BaseRetriever`
  interface, so it plugs into any LCEL chain.

**The vocabulary gap (the most interesting RAG finding).** Alerts speak *feature language* ("flag
RSTR, REJ error rate 1.0"); ATT&CK speaks *adversary language* ("scan for services on remote hosts").
Querying with the raw evidence retrieved irrelevant techniques (e.g. for a port scan, "Clear Network
Connection History" ranked first and T1046 was missing). Fix: an LLM **query-planning** step rewrites
the evidence into ATT&CK vocabulary before searching. The evaluation (section 15) measures how much this
helps. A deterministic seed query is still added so retrieval never depends on the LLM alone.

---

## 9. The LLM layer (workflow/llm.py, workflow/schemas.py)

- **Provider:** Groq (fast inference, free tier) via `langchain-groq`. **Model:** `openai/gpt-oss-120b`
  (largest available, 131k context, supports JSON-schema structured output); change with
  `GROQ_MODEL` in `.env`. All other code depends only on LangChain's chat-model interface, so the
  provider can be swapped by editing one file.
- **temperature = 0:** investigations should be reproducible, not creative.
- **Structured output:** `llm.with_structured_output(Schema, method="json_schema")`. The provider
  constrains generation to the JSON schema derived from the Pydantic model; Pydantic then validates
  it. That's much stronger than "please answer in JSON".
- **Schemas:** `QueryPlan` (hypotheses + queries) and `InvestigationReport` (verdict, confidence,
  summary, hypothesis, key evidence, ≤3 techniques with rationale, actions, false-positive
  considerations). Confidence is low/medium/high, not a fake-precise float: LLM probabilities aren't
  calibrated.

**Resilience (learned the hard way during evaluation):**
- Groq's free tier caps `gpt-oss-120b` at **200k tokens/day**; one investigation costs ~4.3k tokens
  (2 LLM calls), so ~45 investigations/day. The evaluation hit the cap.
- `StructuredWithFallback` (workflow/llm.py) tries the primary model, and **only on HTTP 429
  (rate limit)** moves to `gpt-oss-20b`, which has its own quota. Other errors (bad JSON) are
  *not* hidden by switching models: they go through the workflow's validate/retry edge.
- The model that actually answered each call is recorded in the report (`meta.model`) and in the
  evaluation table, so results from different models are never silently mixed.
- If every model is rate-limited, the workflow fails fast (no pointless retry) and the API returns
  503 with a clear message, leaving the alert re-runnable.
- If query planning returns malformed output, the workflow **degrades gracefully**: it retrieves
  with the deterministic seed query only and records a warning instead of failing the investigation.

**Hallucination controls (be ready to list these in an interview):**
1. The LLM may only cite technique IDs from the retrieved candidate list (prompt rule).
2. `validate` checks this in code; violations trigger a retry *with the specific error as feedback*.
3. After retries run out, invalid IDs are dropped and a warning is recorded (no silent fixes).
4. `finalize` overwrites names/tactics/URLs/mitigations from the official ATT&CK catalog, so even a
   misspelled name from the LLM is replaced by ground truth.
5. The ground-truth label never enters the prompt (would be leakage and make the demo dishonest).
6. Prompts tell the model that an anomaly is not automatically an attack and to lower confidence
   when evidence is weak.

---

## 10. LangGraph workflow (workflow/graph.py)

**Why a graph instead of a simple chain?** A chain is a straight line. Here there is a *loop*
(analyze → validate → analyze on failure) and a *decision* (retry or finish). LangGraph models this
explicitly as a state machine, which is easier to test, visualize and extend (e.g. add a
human-approval node).

**Concepts:**
- **State:** a `TypedDict` (`InvestigationState`) passed through every node. Each node returns
  *only the keys it changes*; LangGraph merges them.
- **Reducers:** `timings` uses a dict-merge reducer and `warnings` uses `operator.add`, so updates
  from different nodes accumulate instead of overwriting.
- **Nodes:** `build_context` (deterministic) → `plan_queries` (LLM) → `retrieve` (vector search) →
  `analyze` (LLM) → `validate` (code) → `finalize` (grounding).
- **Conditional edge:** `route()` after `validate` returns `"analyze"` (retry, max 2 attempts) or
  `"finalize"`.
- **Failure handling:** a malformed LLM output is caught in `analyze` and turned into a validation
  error, so it goes through the same retry path. If no valid report exists after 2 attempts the
  investigation fails loudly (API returns 502, alert status `failed`).
- Every node is timed; the trace (hypotheses, queries, candidates, attempts, timings) is stored with
  the report and shown in the UI. This is *observability* for an AI system.

---

## 11. API and storage (api/)

- **FastAPI:** typed endpoints, automatic validation and docs at `/docs`.
- **Request model:** `Flow` is generated from the 41 feature names with `pydantic.create_model`
  (`extra="forbid"`, all fields required), so a missing or misspelled feature returns HTTP 422.
- **Lifespan:** the detector and DB connection load once at startup. The investigator is created
  lazily on the first investigation (it loads the embedding model and index).
- **SQLite** (stdlib `sqlite3`, no ORM): one table `alerts`. JSON columns hold the flow, top features
  and report. A `threading.Lock` guards the shared connection because FastAPI runs sync endpoints in
  a thread pool.
- **Alert status machine:** `new → investigating → investigated | failed` (back to `new` if the LLM
  is not configured).
- Only anomalies are stored. `true_label` is stored for demo/evaluation only.
- `/simulate` is clearly a demo feature: it replays held-out test flows as if a sensor sent them.

---

## 12. Dashboard (ui/app.py)

- **Streamlit's model:** the whole script re-runs top to bottom on every interaction; widgets
  return their current value. State that must survive reruns goes in `st.session_state` (the
  selected alert); slow, stable data goes in `st.cache_data` (model metrics, 60 s TTL).
- The UI talks **only to the API** (no direct model or DB access), so in Docker it is a separate
  container, and any other client (SIEM, script) gets the same behaviour.
- Tabs: alert queue (selectable table, score histogram with the threshold line, top anomaly
  drivers), investigation (evidence chart, flow details, run/re-run, report, workflow trace), detector
  model (test metrics, recall by category, training curve).
- Demo data and dataset labels are visibly labelled as such.

---

## 13. Testing strategy (tests/)

| File | What it proves |
|---|---|
| test_detector.py | preprocessing shape/dtype, unknown categories don't crash, attacks score ≥10× benign (median), explanations are valid shares |
| test_api.py | /detect stores only anomalies, validation (422), 404s, /simulate + /investigate end to end, /model |
| test_workflow.py | happy path; hallucinated technique → retry with feedback; out of retries → drop + warn; malformed JSON → retry; always malformed → error; label not in context; catalog grounding |

- LLM and retriever are replaced by **test doubles** (`tests/fakes.py`): tests are fast, free,
  deterministic and run offline. The real LLM is exercised by the evaluation script instead.
- Tests that need trained artifacts are skipped (not failed) if artifacts are missing.

Run: `python -m pytest -q`.

---

## 14. Docker (Dockerfile, docker-compose.yml)

- **One image, two services** (`api`, `ui`), so both use identical code and dependencies.
- CPU PyTorch is installed in its own layer (large, rarely changes → cached).
- Runs as a **non-root user**.
- Artifacts and data are **mounted read-only**, not baked in: the image stays small and retraining
  doesn't need a rebuild. Named volumes keep the SQLite DB and the embedding-model cache.
- **Healthcheck** on `/health`; the UI waits for `service_healthy`.
- Ports bound to `127.0.0.1` only (not exposed to the LAN). `.env` is read at runtime, never copied
  into the image (`.dockerignore`).
- **TLS inspection inside containers:** AVG re-signs HTTPS for the Docker VM too, so `pip install`
  failed with `CERTIFICATE_VERIFY_FAILED`. Fix: export AVG's *public* root certificate to
  `docker/certs/*.crt` (git-ignored, machine-specific); the Dockerfile runs
  `update-ca-certificates` and points `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE`/`PIP_CERT` at the system
  bundle. Verification stays on; with no certs present the step is a no-op.
- **Named-volume permissions bug:** the first in-container investigation failed with
  `Permission denied: ~/.cache/huggingface`. Docker created the volume's mount point as root because
  the folder didn't exist in the image. Fix: create it in the Dockerfile owned by the non-root user;
  new volumes copy that ownership.
- **Layer caching:** anything that changes an early `COPY` (even a README in `docker/certs/`)
  invalidates every later layer, including the 200 MB PyTorch install. Order layers from
  least to most frequently changing.
- Verified: `docker compose up` → API healthy → `/simulate` → a full investigation inside the container
  (embedding download + Groq calls) → dashboard renders against the containerized API.

---

## 15. Investigation quality (docs/investigation_review.md)

`scripts/evaluate_investigations.py` runs the *real* pipeline on detector alerts from KDDTest+ (2 per
attack type with a reference mapping + 6 benign false positives) and scores them against
`rag/reference.py`, an author-defined label → technique mapping (not official MITRE ground truth).

60 alerts: 54 attacks across 30 attack types (up to 2 flagged flows each; some types have only one,
others none) + 6 benign false positives. 46 were answered by `gpt-oss-120b`; after its daily quota ran out, the remaining 14 (the last
attack types alphabetically and all 6 benign) were answered by `gpt-oss-20b`. 0 failures.

| Metric | Value |
|---|---|
| Retrieval recall@8, seed query only (no LLM) | 24% |
| Retrieval recall@8, LLM-planned queries + seed | **56%** |
| Mapping accuracy, top-1 / any mapped technique | 32% / 46% |
| Verdicts on attacks | 44 suspicious, 10 malicious |
| Verdicts on benign false positives | 5 suspicious, 1 malicious, **0 benign** |
| Median latency | 27 s |

| Category | n | Retrieval recall@8 | Any-correct | Top-1 |
|---|---|---|---|---|
| DoS | 17 | 47% | 35% | 12% |
| Probe | 11 | 100% | 100% | 100% |
| R2L | 13 | 23% | 15% | 15% |
| U2R | 13 | 62% | 46% | 15% |

**What this means (say it this way in an interview):**
1. **Query planning works.** Rewriting evidence into ATT&CK vocabulary more than doubled retrieval
   recall (24% → 56%). This is the measurable value of the LLM *before* it writes anything.
2. **Retrieval is the bottleneck.** When the right technique is retrieved, the LLM usually picks it
   (46% any-correct vs 56% recall). To improve the system, improve retrieval first (hybrid BM25 +
   dense search, a re-ranker, or a curated network-technique subset).
3. **Probe is solved, DoS is confused with scanning.** A single SYN-flood connection (`flag=S0/REJ`,
   many connections to one host, high error rates) genuinely looks like one probe of a scan;
   distinguishing them needs volume over time, which per-flow features don't carry. The model often
   lists both T1046 and T1499, i.e. it *expresses* the ambiguity.
4. **R2L is weak** for the same reason the detector is weak there: one connection of password
   guessing or warez upload carries little evidence (e.g. warezmaster was mapped to brute force).
5. **The LLM does not filter false positives.** It called all 6 benign alerts suspicious or
   malicious: framed as "an alert from a detector", it leans towards confirming it. Improvements:
   give it the base rate (most alerts are false positives), show the nearest benign examples, or add
   an explicit "is this plausibly benign?" step. Caveat: these 6 were answered by the smaller model.
6. **Calibration:** verdicts are mostly "suspicious" with medium confidence, a cautious default that
   is appropriate given single-flow evidence.

Limits of this evaluation: small n per type, an author-defined reference mapping, and two models
(the per-row model is recorded in `docs/investigation_review.md`).

---

## 16. Environment problems solved (worth mentioning: real engineering)

- **Windows Smart App Control** blocked freshly released compiled wheels (pandas 3.x, pyarrow 26
  `_compute`, scikit-learn 1.9.1 `_random`). Fix: pin older, widely used versions, then scan all 355
  compiled files in the environment with `LoadLibraryExW(DONT_RESOLVE_DLL_REFERENCES)` to find every
  remaining block up front (only unused/optional modules left). SAC was never disabled.
- **AVG antivirus TLS inspection** re-signs HTTPS with its own root certificate. Fix: `truststore`
  makes Python verify against the Windows certificate store (which trusts AVG's root) instead of
  disabling verification. In Docker, the same root certificate is added to the image trust store
  (section 14).
- **Free-tier LLM quota** (200k tokens/day) → rate-limit-aware model fallback (section 9).

---

## 17. Likely interview questions

1. **Why an autoencoder, not a classifier?** Labels are scarce and attacks evolve; it never saw an
   attack yet caught 74% of unseen types. Trade-off: weaker on attacks that look normal per flow.
2. **How did you choose the threshold?** 99th percentile of benign validation scores, a target
   false-positive rate that needs no labels. Not tuned on test.
3. **Why did the test FPR differ from the target?** Distribution shift (`service=private`). In
   production: monitor the alert rate, recalibrate on recent traffic.
4. **What is ROC-AUC vs precision/recall?** Ranking quality vs performance at one threshold.
5. **How do you explain an alert?** Per-feature share of reconstruction error, plus comparison to
   benign percentiles.
6. **What is RAG and why use it here?** Retrieval grounds the LLM in the current ATT&CK knowledge
   base and constrains the allowed technique IDs.
7. **How did you chunk and embed?** 1000-char chunks with overlap, header repeated, BGE-small, query
   prefix, normalized vectors, cosine.
8. **Why not FAISS/Chroma/Pinecone?** 1,290 vectors: brute force is instant; fewer moving parts.
   Would switch at scale.
9. **How do you prevent hallucinations?** Candidate restriction + code validation + retry with
   feedback + catalog grounding + structured output.
10. **Why LangGraph?** Loops and conditional routing as an explicit, testable state machine.
11. **How do you test LLM code?** Fakes for unit tests (deterministic), a separate evaluation script
    with the real model and a reference mapping.
12. **What did evaluation show?** LLM query planning raised retrieval recall from 24% to 56%; scans
    are mapped 100% correctly; DoS is confused with scanning; the LLM doesn't filter false positives.
    Retrieval is the bottleneck (section 15).
13. **What was the hardest bug?** Smart App Control blocking DLLs: looked like library bugs; found
    with a systematic scan.
14. **How would you productionize?** Streaming ingestion (Kafka/Zeek), Postgres, async job queue
    for investigations, auth, drift monitoring and threshold recalibration, analyst feedback loop,
    rate-limit handling, prompt/version tracking.
15. **Data leakage — where could it creep in?** Test-set tuning; the label in the prompt; fitting
    the scaler on all data. All three are avoided explicitly.

---

### CV bullets (all numbers are measured, see sections 5 and 15)

- Built **SentinelAI**, an AI-assisted SOC platform: PyTorch autoencoder anomaly detection + LangGraph
  LLM agent with RAG over MITRE ATT&CK, served via FastAPI, Streamlit and Docker Compose.
- Trained an unsupervised detector on benign traffic only: **ROC-AUC 0.959, precision 93%** on held-out
  NSL-KDD, with **74% recall on 17 attack types never seen in training**; diagnosed a distribution
  shift behind the test false-positive rate instead of tuning on test data.
- Designed a LangGraph investigation workflow (query planning, vector retrieval over 706 ATT&CK
  techniques, JSON-schema structured output, validation with retry, catalog grounding); LLM query
  rewriting **raised retrieval recall from 24% to 56%** on 60 real alerts.
- Added production-minded resilience and testing: rate-limit-aware model fallback, graceful
  degradation, 21 offline pytest tests with LLM fakes, and an automated evaluation harness.

## 18. File map

| Path | Role |
|---|---|
| detector/features.py | column names, categories, preprocessing pipeline |
| detector/model.py | autoencoder + reconstruction error |
| detector/train.py | splits, training loop, early stopping, threshold, artifacts |
| detector/evaluate.py | test metrics + histogram |
| detector/detector.py | inference + per-feature explanation |
| detector/baseline.py | benign quantiles, feature descriptions |
| rag/attack_kb.py | STIX parsing, relationships |
| rag/index.py | chunking, embedding, vector store |
| rag/retriever.py | search, de-duplication, LangChain retriever |
| rag/manual_retrieval.py | numpy retrieval from first principles |
| rag/reference.py | evaluation mapping label → techniques |
| workflow/context.py | evidence text + seed query |
| workflow/schemas.py | Pydantic output schemas |
| workflow/llm.py | Groq wrapper, structured output |
| workflow/graph.py | LangGraph nodes, edges, retry, grounding |
| workflow/service.py | lazy singleton investigator |
| api/main.py, api/db.py | FastAPI endpoints, SQLite store |
| ui/app.py | Streamlit dashboard |
| scripts/ | data download/check, replay, investigation evaluation |
| tests/ | pytest suite + fakes |

## 19. Future work

- Time-window features (per-source failed logins / connection rates) to catch R2L/U2R.
- Hybrid retrieval (BM25 + dense) and a cross-encoder re-ranker to close the vocabulary gap further.
- Supervised baseline (e.g. gradient boosting) for comparison on seen attack types.
- Async investigation queue + analyst feedback (confirm / false positive) to recalibrate.
- Modern dataset (CIC-IDS2017/2018, UNSW-NB15) or Zeek logs.
