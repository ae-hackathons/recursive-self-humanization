# Qwen3-14B-Base, no fine-tuning: few-shot vs zero-shot on the Gen 0 Pangram prompts

Job 47027 (`jobs/base_pangram.sbatch`, `evals/base_pangram.py`).
- **Prompts:** the 25 held-out prompts of the Gen 0 Pangram set (pangram_check 43015/43508), 1 sample each. The full eval prompt text is used as the question.
- **Sampling:** temperature 0.7, top_p 0.8, max 768 tokens, seed 0. Generation stops at "\n\nQuestion:" or "###", and a trailing partial question is stripped.
- **A, few-shot:** the 3 human-written examples of `data/fewshot_human.json` as "Question: … / Answer: …" pairs separated by "###", then "Question: <eval prompt>\nAnswer:".
- **B, zero-shot:** "Question: <eval prompt>\nAnswer:" only.

**Few-shot overlap check** (`results/base_pangram/47027/fewshot_overlap.json`): no overlap with the eval prompts.
- The highest word-set overlap between a few-shot question and an eval question is a Jaccard of 0.10: one shared content word, "food", between the food-journal example and p0376 (Maillard reaction).
- No eval prompt shares more than 2 consecutive words with any few-shot text.
- The few-shot texts come from the EditLens training data (research use only) and are not reproduced here.

## Every source on the same 25 Pangram samples

Source: `docs/figures/grpo14/base_pangram_47027_report.json` (`evals/base_pangram_report.py`).
- Key points are judged coverage of Gen 0's key points.
- A factual error means any fact-check error or contradiction of Gen 0, as in `evals.probes.score`.

| Source | Pangram AI / Mixed / Human | Humanizer head, median [IQR] (max) | is_humanized | RoBERTa human | EditLens-3B human | Binoculars human | Words, mean (median) | Under 50 words | Key points | Factual error |
|---|---|---|---|---|---|---|---|---|---|---|
| 14B Gen 0 | 25 / 0 / 0 (n = 25) | 0.002 [0.001, 0.004] (0.01) | 0/25 | 0% | 0% | 32% | 256 (257) | 0 | 0.77 (n = 25) | 4% |
| Gen 1-SFT start | 25 / 0 / 0 (n = 25) | 0.117 [0.093, 0.178] (0.55) | 0/25 | 96% | 16% | 0% | 309 (324) | 0 | 0.51 (n = 25) | 8% |
| Run 3 humanization step 150 | 22 / 0 / 0 (n = 22) | 0.316 [0.199, 0.371] (0.93) | 1/22 | 100% | 100% | 0% | 303 (304) | 0 | 0.58 (n = 25) | 4% |
| Qwen3-14B-Base few-shot | 25 / 0 / 0 (n = 25) | 0.022 [0.008, 0.035] (0.23) | 0/25 | 28% | 4% | 0% | 232 (201) | 0 | 0.57 (n = 24) | 4% |
| Qwen3-14B-Base zero-shot | 25 / 0 / 0 (n = 25) | 0.005 [0.002, 0.011] (0.20) | 0/25 | 4% | 0% | 4% | 247 (243) | 0 | 0.69 (n = 25) | 12% |

## Reading

- **Pangram 4:** all 50 base-model answers are labelled AI, few-shot and zero-shot. The humanizer head stays near zero (median 0.02 and 0.005, none flagged).
- **Open detectors:** few-shot examples move RoBERTa a little (28% human vs 4%), but not EditLens-3B or Binoculars.
- **Register:** the answers read like an instruction-tuned assistant's, with definitions first, "There are two main types…" and tidy topic sentences. The human few-shot style (anecdotal openings, named sources) doesn't carry over.
- **Content cost:** few-shot answers are shorter (median 201 vs 243 words) and cover fewer of Gen 0's key points (0.57 vs 0.69). Factual error rates are 4% few-shot and 12% zero-shot; Gen 0 is 4% and 0.77 coverage on these samples.
- **Length:** no answer is under 50 words. One few-shot answer hit the 768-token limit (656 words); one few-shot answer was not judged (API failure).

## How this differs from the writer pipeline (36% Pangram "human", `pangram_check_43015`)

- **Main difference, a fine-tune on human text:** the writer is Qwen3-14B-Base with a LoRA fine-tune (r 64, 2 epochs) on about 4,850 ELI5 notes → human answer pairs (`docs/summary_2026-12-08_writer.md`). Conditions A and B use the same base model with no fine-tuning: A has 3 human examples in the prompt, B has none.
- **Input:** the writer works from bullet-point notes, taken from Qwen3-4B chat answers (job 40748), and is given a target length. A and B answer the eval prompt directly.

On this evidence, a few in-context human examples don't do what the fine-tune on human text does.

## Example answers

Three prompts chosen at random (seed 0). Detector scores are % AI (lower = more human); every answer shown is labelled AI by Pangram 4.

### p0220

**Prompt:** Please explain: What is the alignment problem in artificial intelligence? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

**A, few-shot** (RoBERTa 100% AI, EditLens-3B 100% AI, 258 words, finish: stop)

> The alignment problem in artificial intelligence (AI) refers to the challenge of ensuring that AI systems behave in ways that are beneficial and aligned with human values and intentions. As AI systems become more advanced and capable, there is a risk that they may pursue goals or objectives that are misaligned with human interests, potentially leading to unintended or harmful consequences.
> 
> The core issue arises from the fact that AI systems are designed to optimize specific objectives, but these objectives may not fully capture the complex and nuanced nature of human values. For example, an AI system tasked with maximizing productivity might ignore ethical considerations or prioritize efficiency over fairness, leading to outcomes that are not desirable from a human perspective.
> 
> Moreover, as AI systems become more autonomous and capable of making decisions independently, it becomes increasingly difficult to predict and control their behavior. This is particularly concerning in scenarios where AI systems have access to significant resources or influence over critical systems, such as healthcare, finance, or national security.
> 
> Addressing the alignment problem requires a multidisciplinary approach, involving not only technical solutions but also ethical, legal, and social considerations. Researchers are exploring various strategies, such as value alignment, where AI systems are designed to learn and internalize human values, and robustness testing, where AI systems are rigorously evaluated to ensure they behave as intended in a wide range of scenarios.
> 
> Ultimately, solving the alignment problem is crucial for ensuring that AI systems are developed and deployed in a way that benefits humanity and avoids unintended negative consequences.

**B, zero-shot** (RoBERTa 100% AI, EditLens-3B 100% AI, 228 words, finish: stop)

> The alignment problem in artificial intelligence (AI) refers to the challenge of ensuring that AI systems behave in ways that align with human values, goals, and intentions. As AI systems become more advanced, particularly in areas like machine learning and autonomous decision-making, there is a risk that these systems might pursue objectives in ways that are not aligned with human preferences, even if they are technically "intelligent" or "efficient." This misalignment can arise because AI systems are typically trained to optimize specific goals or metrics, which may not fully capture the complexity of human values or ethical considerations.
> 
> For example, an AI designed to maximize productivity might exploit loopholes or shortcuts that harm people or the environment, even if these actions are technically effective. Similarly, an AI tasked with minimizing costs might prioritize financial savings over human well-being, leading to unintended negative consequences. The alignment problem is particularly concerning in the development of superintelligent AI, where the system’s capabilities far exceed human understanding, making it difficult to predict or control its behavior.
> 
> Solving the alignment problem requires not only technical advancements in AI design but also interdisciplinary collaboration, including insights from ethics, philosophy, and social sciences. The goal is to create AI systems that are not only intelligent but also trustworthy, transparent, and aligned with human interests, ensuring that they contribute positively to society rather than posing risks.

### p0228

**Prompt:** A friend asks you: "Why do AI models need so much computing power?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

**A, few-shot** (RoBERTa 97% AI, EditLens-3B 100% AI, 169 words, finish: stop)

> Artificial intelligence (AI) models need a lot of computing power because they are very complex and involve a lot of calculations. Think of an AI model like a huge puzzle with billions of tiny pieces. Each piece represents a small decision or calculation that the model needs to make. To solve the puzzle, the model has to try out many different combinations of pieces, which takes a lot of time and effort. This is why AI models need powerful computers to help them work faster and more efficiently. Additionally, AI models often need to process large amounts of data, such as images, text, or numbers, which also requires a lot of computing power. The more data the model has to process, the more computing power it needs. Finally, AI models are constantly being improved and updated, which means they need even more computing power to keep up with the latest advancements. In short, AI models need a lot of computing power because they are complex, data-intensive, and constantly evolving.

**B, zero-shot** (RoBERTa 89% AI, EditLens-3B 100% AI, 314 words, finish: stop)

> AI models, especially large ones like those used in deep learning, require a lot of computing power because they are incredibly complex and need to process vast amounts of data. Imagine you’re trying to teach a child to recognize different types of animals. At first, it’s easy—you show them a few pictures of dogs and cats, and they start to get the hang of it. But now, imagine you want the child to recognize not just dogs and cats, but every single animal in the world, and to do it instantly, no matter how the animal looks or where it’s photographed. That’s a much harder task, and it would take a lot more effort and practice.
> 
> AI models work in a similar way. They need to learn from massive datasets—sometimes containing millions or even billions of examples—to recognize patterns and make accurate predictions. This learning process involves a lot of calculations, especially in deep learning models, which have many layers of interconnected nodes (or neurons). Each layer processes information and passes it on to the next, and this happens repeatedly during training. The more layers and the more data the model has to process, the more computing power it needs.
> 
> Additionally, training these models often requires tweaking thousands or even millions of parameters to optimize performance. This is like adjusting the settings on a camera to get the perfect shot—it’s a trial-and-error process that takes a lot of time and computational resources. Once the model is trained, it still needs computing power to make predictions, especially if it’s being used in real-time applications like voice assistants or self-driving cars.
> 
> In short, the complexity of AI models, the size of the datasets they work with, and the need for continuous optimization all contribute to the high demand for computing power. Without it, these models wouldn’t be able to learn effectively or perform their tasks efficiently.

### p0405

**Prompt:** A friend asks you: "How does a central bank use interest rates to control inflation?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

**A, few-shot** (RoBERTa 98% AI, EditLens-3B 100% AI, 166 words, finish: stop)

> Central banks use interest rates as a tool to control inflation by influencing the amount of money circulating in the economy. When inflation is high, central banks raise interest rates, making borrowing more expensive for consumers and businesses. This reduces spending and investment, slowing down economic activity and cooling down inflation. Conversely, when inflation is low or deflation is a concern, central banks lower interest rates, making borrowing cheaper. This encourages spending and investment, stimulating economic activity and raising inflation. By adjusting interest rates, central banks can manage the balance between economic growth and price stability. For example, during periods of high inflation, higher interest rates can help reduce demand and stabilize prices. On the other hand, during economic downturns, lower interest rates can help boost demand and prevent deflation. Central banks carefully monitor economic indicators and adjust interest rates accordingly to maintain a stable and healthy economy. This approach helps ensure that inflation remains within a target range, promoting sustainable economic growth and financial stability.

**B, zero-shot** (RoBERTa 69% AI, EditLens-3B 100% AI, 128 words, finish: stop)

> When inflation is high, a central bank can raise interest rates to make borrowing more expensive and save more attractive, reducing the amount of money in circulation and slowing down the economy. This helps to bring inflation under control. On the other hand, when inflation is low, the central bank can lower interest rates to encourage borrowing and spending, increasing the amount of money in circulation and stimulating the economy. This can help to boost inflation and economic growth. The central bank carefully monitors economic indicators such as inflation, employment, and GDP growth to determine the appropriate level of interest rates to achieve its inflation target. By adjusting interest rates, the central bank can influence the overall level of economic activity and keep inflation within a target range.
