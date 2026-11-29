import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Dict, Any, List, Optional

import litellm

from xag329a_a3.api_manager import APIManager
from xag329a_a3.multi_lm_agent import MultiLMAgent

# A local model served by Ollama, so Part 4 spends no OpenRouter credits. Any LiteLLM
# model id works here; local ones are recognized by their "ollama" prefix.
DEFAULT_RESEARCH_MODEL = "ollama_chat/qwen3.8:27b"


def _is_local(model: Optional[str]) -> bool:
    return bool(model) and model.startswith(("ollama/", "ollama_chat/"))


# Subclassing MultiLMAgent means `generate`, `decompose_query`, and
# `iterative_refine` are available here as building blocks for `research`.
class DeepResearchAgent(MultiLMAgent):
    def __init__(
        self,
        api_manager: APIManager,
        research_model: str = DEFAULT_RESEARCH_MODEL,
        max_sub_questions: int = 5,
        results_per_question: int = 3,
        context_window: int = 16384,
    ):
        super().__init__(api_manager)
        self.research_model = research_model
        self.max_sub_questions = max_sub_questions
        self.results_per_question = results_per_question
        # Ollama's default context is 2048 tokens, too small for a dozen search results.
        self.context_window = context_window

    def _local_generate(self, prompt: str, temperature: float = 0.3) -> Optional[str]:
        """Calls a local Ollama model directly, or returns None if the call fails.

        `generate_llm` is tuned for OpenRouter: its 120s timeout is too short for a 27B
        model writing a report on a laptop, and it cannot set Ollama's context size.
        """
        args = {
            "model": self.research_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "timeout": 900,
            "num_ctx": self.context_window,
            # Thinking mode can add minutes of hidden reasoning per call on a laptop.
            "think": False,
        }
        try:
            response = litellm.completion(**args)
        except Exception:
            # Older Ollama versions, or models without a thinking mode, may reject `think`.
            args.pop("think")
            try:
                response = litellm.completion(**args)
            except Exception as e:
                print(f"Local model call failed ({self.research_model}): {e}")
                print("Is Ollama running? Start the Ollama app or run `ollama serve`.")
                return None
        content = response["choices"][0]["message"]["content"] or ""
        # Some model/Ollama combinations leave the reasoning inline in <think> tags.
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content or None

    def generate(self, query: str, model: str = "openrouter/meta-llama/llama-3.1-8b-instruct",
                 temperature: None | float = None) -> Optional[str]:
        """Same as MultiLMAgent.generate, but local models go through `_local_generate`."""
        if _is_local(model):
            return self._local_generate(query, temperature if temperature is not None else self.generation_temp)
        return super().generate(query, model=model, temperature=temperature)

    def _plan(self, query: str, today: str) -> Optional[List[str]]:
        """Breaks the research question into focused web-searchable sub-questions, or None if the model fails."""
        prompt = f"""
        You are planning a research report. Today's date is {today}.

        Research question:
        {query}

        Break it into at most {self.max_sub_questions} focused sub-questions that together cover the whole question,
        each answerable by one web search. Cover the distinct aspects the question names (for example developments,
        challenges, companies, policies, measured impacts, timelines), and put the specific years or time period from
        the question into every sub-question so the search returns results from the right time.

        Output only the sub-questions, each wrapped in <sub-query>...</sub-query> tags.
        """
        reply = self._local_generate(prompt, temperature=0.2)
        if not reply:
            return None
        sub_questions = [part.split("</sub-query>")[0].strip()
                         for part in reply.split("<sub-query>") if "</sub-query>" in part]
        return [q for q in sub_questions if q][: self.max_sub_questions] or [query]

    def research(self, query: str) -> Dict[str, Any]:
        """
        Conducts deep research on a given query.

        Args:
            query: Complex research question to investigate

        Returns:
            Dictionary containing:
            - report: str, synthesized findings with citations
            - sources: List[str], list of source URLs or references
        """
        ### TODO: YOUR CODE STARTS HERE
        today = date.today().isoformat()

        # 1. Plan: split the question into sub-questions (local model).
        sub_questions = self._plan(query, today)
        if sub_questions is None:
            # The model is unreachable; stop before spending search credits.
            return {"report": "Error: the research model is unavailable, so no research was done.", "sources": []}
        print(f"  [research] {len(sub_questions)} sub-questions: {sub_questions}")

        # 2. Search: one Tavily search per sub-question, in parallel. Calling the search
        #    tool directly skips route_query, whose router model is an OpenRouter call.
        with ThreadPoolExecutor(max_workers=len(sub_questions)) as executor:
            search_results = list(executor.map(
                lambda q: self.api_manager.tavily_search(q, num_results=self.results_per_question),
                sub_questions,
            ))

        # 3. Number each unique source once, so the report can cite it as [n].
        sources: List[str] = []
        source_ids: Dict[str, int] = {}
        evidence_blocks = []
        for sub_question, hits in zip(sub_questions, search_results):
            lines = [f"Sub-question: {sub_question}"]
            for hit in hits:
                url = hit.get("url")
                if hit.get("error") or not url:
                    continue
                if url not in source_ids:
                    sources.append(url)
                    source_ids[url] = len(sources)
                # Page text is richer than the 512-character snippet, but capped so a
                # dozen sources still fit in the local model's context window.
                text = (hit.get("webpage_content") or hit.get("snippet") or "")[:1200]
                lines.append(f"[{source_ids[url]}] {hit.get('title', '')} ({url})\n{text}")
            evidence_blocks.append("\n".join(lines))

        if not sources:
            return {"report": "No sources could be retrieved for this question, so no report was written.",
                    "sources": []}

        # 4. Synthesize the report from the numbered evidence (local model).
        evidence = "\n\n".join(evidence_blocks)
        prompt = f"""
        You are a research analyst. Today's date is {today}. Write a report answering this research question:
        {query}

        Use ONLY the numbered sources below. Each source is tagged [n].

        {evidence}

        Requirements:
        - Start with a one-line title, then write 4 to 5 paragraphs. Begin each paragraph with a short bold heading,
          for example **Overview**, **Key developments**, **Challenges**, **Outlook**.
        - Support every factual claim with inline citations such as [1] or [2][3], using only the numbers above.
        - Track time carefully: give the month and year of each event as the sources state them, describe developments
          in chronological order, and never invent a date a source does not give. Distinguish announcements and plans
          from things that have actually happened.
        - Include specific names, figures, and dates from the sources rather than generalities.
        - If the sources disagree or leave part of the question unanswered, say so plainly.
        - Do not add a reference list at the end; it is added for you.
        """
        report = self._local_generate(prompt, temperature=0.4)
        if not report:
            return {"report": "Error: the research model failed to write a report.", "sources": sources}

        # 5. Keep only the sources the report actually cites, and list them at the end.
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", report) if 1 <= int(n) <= len(sources)})
        cited_sources = [sources[n - 1] for n in cited] or sources
        references = "\n".join(f"[{n}] {sources[n - 1]}" for n in cited) or \
            "\n".join(f"[{i}] {url}" for i, url in enumerate(sources, 1))
        return {"report": f"{report}\n\nSources:\n{references}", "sources": cited_sources}
        ### TODO: YOUR CODE ENDS HERE
