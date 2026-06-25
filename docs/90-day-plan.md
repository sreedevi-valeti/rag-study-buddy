# 90-Day AI Agents Learning Plan

> New to AI · basic Python + AWS · 8–10 hrs/week · $300 GCP credits (90 days)
> Goal: learn deeply, build 2–3 real deployed projects, boost profile.

## Design principles (why it's built this way)
1. **Learn → Build → Reflect every week** (spaced practice — makes it stick).
2. **One codebase that grows** (RAG → support agent → infra agent) so concepts compound.
3. **Mapped to the 5 course papers** — apply what you read.
4. **Free first, credits last** — learning is $0; credits only at deploy; budget alert on day one.
5. **Build-in-public** — each project = GitHub repo + LinkedIn post.
6. **Core vs stretch** — Projects 0–1 are core; 2–3 are stretch. Finish 2 deeply > half-do 4.

## The 13 weeks (~8–10 hrs each)

### Phase A — Foundations & RAG (free)
- [ ] **Week 1** — Learn: LLM, tokens, prompt, embedding, similarity, chunking, retrieval, RAG. Build: run + understand the RAG line-by-line; experiment with chunk size & top-k. *(Day 1)*
- [ ] **Week 2** — Learn: context engineering, grounding, hallucination, citations. Build: web UI; tune the prompt; first GitHub repo + README. *(Day 1)*

### Phase B — Tools & your first agent
- [ ] **Week 3** — Learn: agent vs chatbot, the agent loop, tool calling, MCP. Build: turn the RAG into an agent with 1 tool. *(Day 2)*
- [ ] **Week 4** — Learn: Google ADK basics, vector DBs (ChromaDB). Build: **Project 1 Support Agent** — RAG over support docs + mock tool. *(Day 2)*
- [ ] **Week 5** — Learn: GCP billing, Cloud Run, Docker, Vertex vs AI Studio. Build: **deploy** to Cloud Run → live URL. LinkedIn #1. *(Day 2, ~$5)*

### Phase C — Grow into cloud (guided stretch)
- [ ] **Week 6** — Learn: Agent Skills, progressive disclosure, procedural memory, context rot. Build: refactor support agent into a skill. *(Day 3)*
- [ ] **Week 7** — Learn (inline): AWS IAM, S3 buckets, security groups. Build: **Project 2 Infra Agent** — reads an AWS config & explains it. *(Day 3)*
- [ ] **Week 8** — Learn: agent memory, rules engines, security-linting. Build: "flag risky settings" skill; test on bad configs. *(Day 3)*
- [ ] **Week 9** — Learn: multi-step reasoning, polish. Build: finish infra agent + README. LinkedIn #2. *(Day 3, ~$5)*

### Phase D — Make it trustworthy
- [ ] **Week 10** — Learn: evaluation, eval vs testing, LLM-as-judge, trajectory. Build: `eval.py` + Q&A dataset; score the agent. *(Day 4, ~$5)*
- [ ] **Week 11** — Learn: prompt injection, guardrails, PII. Build: add guardrails to both agents; break then fix. *(Day 4)*

### Phase E — Production & capstone
- [ ] **Week 12** — Learn: spec-driven dev, observability, logging/tracing. Build: write a spec; add logging; clean prod deploy. *(Day 5, ~$15)*
- [ ] **Week 13** — Wrap: capstone or Kaggriculture; 3 READMEs; LinkedIn #3; apply Google-for-Startups credits. *(~$10)*

## Weekly rhythm
- **Mon–Tue (~3h):** learn the concepts + read the paper section.
- **Wed–Fri (~5h):** build it together, understand each line.
- **Weekend (~1–2h):** reflect + document. Every ~4 weeks, redo a small earlier exercise from memory.

## By Day 90
Deep understanding · 2–3 deployed projects + live URLs · 3 GitHub repos + LinkedIn posts · credits to spare.

_Resume anytime by telling Claude: **"resume ai agents"**._
