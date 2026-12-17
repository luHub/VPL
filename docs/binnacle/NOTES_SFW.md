# NOTES
*A collection of notes, reflections, and architectural ideas.*

---

## Back to VPL

The initial paper should remain humble and incomplete, as LLMs tend to hallucinate after several iterations. While an LLM-assisted Proof of Concept (PoC) provided a rough structure, it introduced too many inconsistencies. Moving forward, I am writing a human-authored version—imperfect English and all—to keep the logic grounded.

### Abstract
This project explores a vector space framework for programming that bridges abstract semantics, programming languages, and physical implementations across analog, digital, and quantum circuits. The long-term goal is to determine which algorithms or components are best suited for software versus hardware execution using a unified mathematical model called the **Vector Phasor Language (VPL)**. We envision VPL running on a **Vector Evolution Machine (VEM)**, exploring hardware paradigms beyond the traditional Von Neumann architecture by combining dynamical systems, abstract semantics, and quantum realizations.

### Introduction
To translate abstract logic into VPL, we start with a Backus-Naur Form (BNF) representation and map its rules into three distinct vector spaces:
* **Matrix M:** Acts as a wiring or connection board between statements.
* **Matrix D:** Holds the data vector space.
* **Matrix C:** Manages control flow structures.

Because this model obeys linear algebra, it maps directly onto physical circuits—allowing us to ask how a `while` loop behaves as a circuit oscillation, a phasor, or a state jump within Matrix M.

### VPL Computational Model for Assignments
Until all required semantics are mapped, we define the baseline system as the tuple $\{M, C, D, A\}$, representing four spaces: connections (M), control (C), data (D), and vectorized statements (A).

---

## Operational Models: Bridging Dev and Infra

Splitting application development and infrastructure into isolated departments creates blind spots: infrastructure teams discover what is running too late, and developers do not know where their code lives. In cloud environments, this gap wastes resources when engineers rebuild features that a cloud provider already offers natively.

To fix this, I propose adding a dedicated human bridge between teams:

```text
(Devs) <--- [Dev/Infra Bridge] ---> (Sys/Infra Admins)

|<------- Team Dev ------->|<----- Team DevOps ----->|
```

* **How it works:** Software engineers still need working systems knowledge, while SREs and sysadmins own patching, updates, and deep administration. The bridge engineer handles daily tickets, Terraform configurations, and CI/CD pipelines across multiple repositories.
* **Why it works:** Instead of waiting weeks for context-free ticket queues, teams get immediate architectural feedback (e.g., catching expensive cloud designs early), stronger cross-team trust, and a healthier bus factor when admins take time off.

---

## VPL Prototype Example

Returning to VPL after exploring cloud architectures, a non-iterative sequence of assignments can be modeled with binary matrices and affine transformations (Ax + b):

```text
0: x = x + a   -->   x'   = Ix + a
1: x = x + b   -->   x''  = Ix + b
2: x = x + c   -->   x''' = Ix + c
```

By defining a state vector $V = [v(0), v(1), v(2)]^T$ with one active step at a time—such as $v(0) = [1, 0, 0]^T$—and applying transition matrix M over data vector $D = [x', x'', x''']$, each multiplication steps sequentially through the program states before we introduce loop controls in C.

---

## Software Craftsmanship & Design Philosophy

### 1. "Softer" AI-Assisted Systems vs. Classical Software
Agentic AI design is simply another tool on the shelf, not a replacement for classical software engineering. While critical systems require strict grammars, soundness, and completeness, non-critical workflows benefit from data-driven guidance that suggests optimal paths while leaving final decisions to the user. You can tell an approach is misaligned when complexity explodes—often caused by over-engineering or choosing the wrong level of abstraction just to showcase cleverness.

### 2. Artisans vs. Metric-Driven Builders
Software engineering is a craft learned through hands-on practice, not linear productivity metrics.
* **Metric-driven builders** rely solely on KPIs and imitation without understanding the underlying system, leaving them vulnerable whenever the industry shifts.
* **Craftspeople** treat IDEs, languages, and LLMs as mere tools. They start with intuition, build small incremental changes, and study how their code behaves three or four layers deep.

### 3. Psychology and Personal Reflection in Code
Conway's Law notes that systems mirror an organization's communication structure, and the same applies to individual mindset:
* **Mindset shapes architecture:** A disorganized approach yields tangled code, fear of sharing produces obscure logic, and rigid perfectionism creates inflexible systems disguised as "clean code."
* **Case Study (TempleOS):** Built solo by Terry Davis, TempleOS illustrates how a creator's unique psyche directly shapes a system's architecture. Similarly, singular, clear visions often outperform fragmented "design-by-committee" software.
* **Mindful LLM usage:** Relying blindly on LLMs skips the vital exercise of personal reflection, risking a flood of shallow applications.

### Practical Design Recipes
* **Avoid early vendor lock-in:** Design for your actual requirements before adopting cloud-vendor patterns.
* **Write PoCs yourself:** Build early proofs of concept manually so you truly understand the problem space before bringing in AI tools.
* **Keep learning across domains:** Combine concrete knowledge (physics, electronics) with abstract disciplines (math, philosophy, linguistics) so you have richer mental models to draw from.
* **Question rigid processes:** Adapt methodologies to your current context rather than following outdated rules out of habit.

---

## Research Roadmap & Log (October 2025)

* **Literature Review:** Revisit John Backus on equational reasoning (comparing it with vectorial reasoning) and Edsger Dijkstra's *A Primer of ALGOL 60 Programming* to explore how external chaos interacts with internal system states.
* **Hybrid Hardware Vision:** Benchmark analog, digital, and quantum implementations to run each part of a VPL program on its ideal physical medium.
* **Compiler & Grammar (`v0.0.2` → `v0.0.3`):** After generating plenty of entertaining experimental noise in `v0.0.2`, the next step is grounding the compiler in a clean C-like grammar, adding full unit tests, implementing a Fast Fourier Transform (FFT), and formally verifying each section.
* **Observation Matrix *(Postponed)*:** A future expansion where an external system observes VPL's vector states and runs inference on them.
* **Semantic Noise (`2025-10-16`):** Investigate whether translating constructs like a `while` loop into different physical hardware introduces measurable "semantic noise."
* **Specialization vs. Generalization (`2025-10-16`):** Treat specialization and generalization not as opposites, but as a breathing cycle—expanding outward for context and contracting inward for depth.
* **Rethinking `while` Loops (`2025-10-11`):** Examine whether `while` loops can be expressed purely through linear algebra, mapped to physical oscillators, and reasoned about in entirely new ways.

## 12-2026 How to balance between abstraction and implementation 

While reasoning about how to create a computational model and different implementations got me with interesting question how to balance between pure abstraction and a realization. So lets say I use a Symbol to describe a set of possible options. If the symbol the options are too broad, then the symbol does nothing, if the symbol describe a narrowed set then the other options are sorted out... So even the selection of a symbol is an act of balance, a trade off. In VPL, I am going to stop for a while the computational model for now and do some experiments. Later go back to the model. Like an emerging computation model, I would like to have branches of exploration, some of those that will be useful and some that won't.

## 17-12-2026 Status: Why Specs Are Scaffolding, Not Software

With the advent of LLMs, the software industry—and perhaps society as a whole—has been flooded with new viewpoints. Some are valid and some are not, though validity always depends on context. Our challenge is finding the balance between alternative approaches to software engineering that make sense and those that don't.

What requires my immediate attention is how to guide these processes. For me, the solution is shifting focus to the right level of abstraction. Like a seasoned investor tracking the stock market, I am going to measure the following nine metrics across three core areas:

### The Investor Scorecard

* **Codebase & Architectural Health**
  
  1. **Sunk Cost Accumulation:** Investment trapped in dead-end specifications and brittle generated code.
  2. **Architectural Drift:** How far the system strays from its intended design over time.
  3. **Signal-to-Noise Ratio:** The clarity of useful logic versus bloated, ambiguous context.
* **Human & Maintainer Limits**
  
  4. **Cognitive Overload:** The mental strain required to reason about the system.
  5. **Comprehension Debt:** The cost of onboarding and transferring knowledge when humans haven't written or internalized the code.
  6. **Maintainer Complexity Ceiling:** The threshold where system complexity exceeds what humans can safely maintain.
* **Product & Business Reality**
  
  7. **Time to Customer:** The speed of initial delivery.
  8. **Customer Usage:** Real-world adoption and delivered value.
  9. **Adaptation Velocity:** How quickly the software can pivot when the product vision evolves.

### The Trap of Spec-Driven Development

Specifications have existed in engineering for centuries. A spec is *"a detailed list of requirements, dimensions, materials, or standards that a product, design, system, or service must meet."* In electrical engineering, if you need to buy a cable or a breaker, you study existing device specs to write the spec for your broader system.

In classical engineering (electrical, mechanical, electronics), this rigidity is mandatory because you cannot simply "recompile" a physical component after ordering it. A single specification passes through Conceptual Engineering, Detail Engineering, and Procurement. Months or years later, a physical part arrives, and if everything was done right, it fits seamlessly into the next component. Even with advanced tools and savvy teams, mistakes still slip into production—forcing engineers to make painful adjustments on the fly.

Spec-driven LLM development assumes that feeding natural-language specs to an AI mimics how classical engineering translates a spec into a physical product. In doing so, it accidentally reinvents the rigid Waterfall model we spent decades escaping—turning *soft*ware into something brittle.

### Code Is the Real Specification

The flaw with spec-driven development is natural human language. It is full of ambiguities, flawed syllogisms, and constructs that defy logic—not to mention the unavoidable unknowns of any project. Programming languages were invented precisely to eliminate that ambiguity. Trying to replace code with English specifications moves our level of abstraction *backward*, not forward.

When you build a workflow around LLM-generated code from bloated specs, the scorecard tells the real story:

* **Sunk Cost Accumulation (1)** locks you into maintaining giant, brittle spec documents you can no longer abandon.
  
* **Signal-to-Noise Ratio (3)** drops and **Architectural Drift (2)** accelerates as ambiguous prompts generate inconsistent code patterns.
  
* **Cognitive Overload (4)** and **Comprehension Debt (5)** skyrocket when no human actually understands the generated system, pushing you past your **Maintainer Complexity Ceiling (6)**.
  
* Meanwhile, **Time to Customer (7)** might look fast initially, until **Adaptation Velocity (9)** stalls because nobody can safely change the codebase to match real **Customer Usage (8)**.

### Software as Codified Intent

Writing code has never been the real bottleneck; if you can learn your native language, you can learn any programming language. The real challenge is building software that people actually use—and keeping it reliable, adaptable, and maintainable as the world around it changes. Raw generation speed does not solve that.

The deeper issue is treating software like a physical product to be manufactured and shipped. It isn't. **Software is codified intent**, and that intent must be carefully crafted for maintainability. Working in a lower-level programming grammar isn't busywork—it is the exact exercise that forces us to discover and clarify our true intent.

Moving forward, I am separating the **intent** from the **spec**. I will use specs strictly as throwaway scaffolding—tools, tests, and PoCs—to clarify my thinking, while keeping the actual codebase as clean, small, and human-owned as possible.
   
