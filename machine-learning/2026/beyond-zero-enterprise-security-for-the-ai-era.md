# Meta Information

- URL: [Beyond Zero: Enterprise Security for the AI Era](https://arxiv.org/abs/2605.22985)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Valente, J. & Zalewski, M. (2026). Beyond Zero: Enterprise Security for the AI Era. Preprint, accepted for publication in ACM Queue.

> [!CAUTION]
> The full text could only be retrieved as a condensed overview (ar5iv). This summary reflects that overview; details such as exact table cells and wording may differ from the paper. The paper is conceptual: it has no formulas, datasets, or quantitative experiments.

# Overview

The authors (Alphabet Security) argue that application-centric zero trust, as in Google's 2014 BeyondCorp model, breaks down when AI agents act on behalf of users. They propose **Beyond Zero**: authorization decided per *resource* and per *action*, for humans and agents alike, at machine speed.

**Applicability**: security architects, platform/identity teams, and policy-standards bodies at organizations deploying autonomous agents that access internal documents, APIs, and data stores.

# The Problem

- **Access volume**: agents issue far more requests than humans, so per-session or per-application trust is too coarse.
- **Data growth**: data volume and sensitivity are increasing, so access to a single document may matter more than access to an application.
- **AI-enabled attackers**: attacks are faster and more automated.
- **Ambient authority**: an agent inherits all of its user's permissions even when a task needs only a few, so a hijacked or misbehaving agent can reach everything.

# The Solution: Beyond Zero vs. BeyondCorp

Five features: (1) resource/action-based security, (2) blended static and dynamic policy, (3) automatically enriched context, (4) automated investigation, (5) challenges and containments.

| Aspect | BeyondCorp (application-centric) | Beyond Zero |
|---|---|---|
| Trust boundary | Application / session | Individual resource and action |
| Decision speed | Human-paced | Machine speed |
| Policy | Mostly static | Static + dynamic |
| Context | Device and user state | Auto-enriched, includes intent and agent activity |
| Investigation | Mostly manual | Automated |
| Response | Allow / deny | Allow / deny / challenge, plus containment |

# Architecture

Input: an access request (accessor = human or agent, resource, action) plus event streams. Output: **Allow**, **Deny**, or **Challenge**.

1. **Autonomous Governance**: builds and maintains a live "Enterprise Security World Model": who accessors are, which data is sensitive, and how work is assigned.
2. **Event Intake**: ingests server-side logs, client-side logs, and agent activity logs.
3. **Reasoning Engine**: fast policy evaluation at access time; slower inference for deeper analysis in the background.
4. **Challenge Infrastructure**: issues *challenges* (e.g., justification request, security-key touch) and *containments* (durable access restrictions).

Calculation order (pseudocode):

```
on request(accessor, resource, action):
    ctx = enrich(request, world_model, recent_events)
    decision = fast_policy(ctx)              # static + dynamic rules
    if decision == CHALLENGE:
        if challenge_passes(accessor): decision = ALLOW
        else: decision = DENY
    log(request, decision)                   # feeds Event Intake
async: deep_inference(events) -> update world_model, apply containment
```

# End-to-End Example

A "rogue" sales agent tries to read a highly confidential strategy document outside its assigned work. The reasoning engine flags the mismatch, issues challenges that go unmet, and finally applies a containment restricting the agent's access.

# Industry Accelerators

- Open architectures for agent introspection.
- Standards for agent identity and request annotation.
- Pluggable external policy decision points.
- NIST's agent-security effort is noted as relevant.

# Experiments

- Dataset: none (conceptual/architectural paper).
- Results: none; validation is by the illustrative example above.
- Reference cited: Ward & Beyer, "BeyondCorp: A New Approach to Enterprise Security", ;login: 39(6), 2014.

# Differences from Related Approaches

- **BeyondCorp / zero trust**: decides access per application and session; Beyond Zero decides per resource and action and adds an explicit Challenge outcome and containment.
- **Static RBAC/ABAC**: fixed rules; Beyond Zero blends them with context-driven dynamic evaluation and automated investigation.
