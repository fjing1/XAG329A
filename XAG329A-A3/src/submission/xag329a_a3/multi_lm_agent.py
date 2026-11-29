from typing import Dict, Any, List, Optional, Sequence
from concurrent.futures import ThreadPoolExecutor
from xag329a_a3.api_manager import APIManager
from xag329a_a3.utils import generate_llm

DEFAULT_FUSION_SAMPLE_MODELS = (
    "openrouter/meta-llama/llama-3.1-8b-instruct",
    "openrouter/openai/gpt-oss-20b",
)


def _summarize_results(results: Any) -> Any:
    """Drops `tavily_search`'s full page text, keeping its snippet.

    Search results carry both `snippet` and the whole `webpage_content`, and the
    refinement history is re-serialized on every iteration, so passing pages
    through crowds out the reasoning the model needs to do.
    """
    if isinstance(results, list):
        return [
            {key: value for key, value in item.items() if key != "webpage_content"}
            if isinstance(item, dict) else item
            for item in results
        ]
    return results


def _step_result(sub_query: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Records one sub-query and the outcome `route_query` reported for it."""
    step = {
        "sub_query": sub_query,
        "api": result.get("api_used"),
        "params": result.get("params"),
        "results": result.get("results"),
    }
    if "error" in result:
        step["error"] = result["error"]
    return step


class MultiLMAgent:
    """A class to manage multiple language models for generation, iterative refinement, and fusion"""
    
    def __init__(
        self,
        api_manager: APIManager,
        decomposition_model: str = "openrouter/meta-llama/llama-3.3-70b-instruct",
        iterative_refinement_model: str = "openrouter/meta-llama/llama-3.3-70b-instruct",
        fusion_model: str = "openrouter/meta-llama/llama-3.1-8b-instruct",
        fusion_sample_models: Sequence[str] = DEFAULT_FUSION_SAMPLE_MODELS,
        generation_temp: float = 0.7,
    ):
        """Initializes the MultiLMAgent.

        Args:
            api_manager (APIManager): An instance of APIManager for API interactions.
            decomposition_model (str): Model used for query decomposition.
            iterative_refinement_model (str): Model used for iterative refinement.
            fusion_model (str): Model used for fusing responses.
            fusion_sample_models (Sequence[str]): Models sampled for fusion.
            generation_temp (float): Temperature for language model generation.
        """
        ### TODO: YOUR CODE STARTS HERE
        self.api_manager = api_manager
        self.decomposition_model = decomposition_model
        self.iterative_refinement_model = iterative_refinement_model
        self.fusion_model = fusion_model
        # Copy into a list so a caller's sequence can't be mutated through the agent.
        self.fusion_sample_models = list(fusion_sample_models)
        self.generation_temp = generation_temp
        ### TODO: YOUR CODE ENDS HERE

    def generate(
        self, 
        query: str, 
        model: str = "openrouter/meta-llama/llama-3.1-8b-instruct",
        temperature: None | float = None,
    ) -> Optional[str]:
        """Generates a response to the query using the specified model, or None if the call fails."""
        if temperature is None:
            temperature = self.generation_temp

        # Hint: use `generate_llm` function from `utils.py`.
        # Hint: https://docs.litellm.ai/docs/providers/openrouter or https://openrouter.ai/docs/quickstart

        ### TODO: YOUR CODE STARTS HERE
        messages = [
            {"role": "system", "content": "You are a helpful, accurate, concise, professional assistant. Answer the user's question directly and concisely."},
            {"role": "user", "content": query},
        ]
        response = generate_llm(model, messages, temperature=temperature)
        ### TODO: YOUR CODE ENDS HERE

        # `generate_llm` returns None once its retries are exhausted (e.g. a rate
        # limit), so every caller below has to tolerate a missing response rather
        # than let one throttled request abort a whole evaluation run.
        if not response:
            print(f"Generation failed for {model}.")
            return None
        return response
    
    def single_LM_with_single_API_call(self, query: str, model: str) -> str:
        """Generates a response by querying the API manager for the necessary data and then using an LM to generate a final response based on the API output."""

        # HINT: This is the whole pipeline in two moves: one tool call, then one LM call.
        # The API manager's `route_query` already picks a tool, fills in its arguments,
        # and runs it, so there is no tool choosing to do here -- what comes back is the
        # raw tool output along with which tool produced it.
        # Then have an LM turn that raw output into an answer, via `self.generate`.
        # Give it both the original question and the tool's output, since neither alone is
        # enough, and ask it to state the final answer plainly at the end: `evaluate_qa`
        # grades the text this returns.
        # prompt_help.md has a prompt suggestion for the routing call.
        ### TODO: YOUR CODE STARTS HERE
        # Move 1: one tool call. route_query picks the tool, fills its arguments, and runs it.
        api_output = self.api_manager.route_query(query)

        # Show the model which tool ran and with what arguments: a weather result
        # alone doesn't say which city, date, or hour it is for.
        tool_line = f"Tool used: {api_output.get('api_used')} with parameters {api_output.get('params')}"
        if "error" in api_output:
            # Tools fail in normal operation (rate limits, unknown places), so pass the
            # error along instead of crashing; the model can still say what it knows.
            api_section = f"The API call failed with this error: {api_output['error']}"
        else:
            # _summarize_results drops Tavily's full page text and keeps the snippet.
            api_section = f"Here is the response from the API: {_summarize_results(api_output.get('results'))}"

        prompt = (
            f"Here is the query: {query}\n"
            f"{tool_line}\n"
            f"{api_section}\n"
            "Generate a concise and accurate response to the query based on the API response. "
            "If the API response does not contain what the query needs, say so. "
            "Clearly state your final answer at the end of the response."
        )

        # Move 2: one LM call that turns the raw tool output into an answer.
        response = self.generate(prompt, model=model)
        if response is None:
            # evaluate_qa grades the returned text, so always hand back a string.
            return "Error: the model failed to generate a response."
        return response
        ### TODO: YOUR CODE ENDS HERE

    def _get_query_decomposition_prompt(self, query: str) -> str:
        """Helper function to generate a prompt for the LLM to decompose the query into sub-queries."""

        # Hint: A helpful way structure the output is to enclose each sub-query in <sub-query>...</sub-query> tags. You should provide the model with instructions on how to decompose the query into sub-queries.
        # prompt_help.md has a prompt suggestion
        ### TODO: YOUR CODE STARTS HERE
        # The decomposer has to know what each tool can do, or it will write
        # sub-queries no single tool can answer.
        api_functions_str = "\n".join(
            f"- {name}: {(api_func.__doc__ or '').strip()}"
            for name, (api_func, _) in self.api_manager.api_functions.items()
        )
        prompt = f"""
        Your task is to break down the following user query into the minimal set of sub-queries needed for the API manager to answer it effectively.

        User query:
        {query}

        Available API functions:
        {api_functions_str}

        Guidelines:
        - Each sub-query should be enclosed in <sub-query>...</sub-query> tags.
        - Sub-queries should be distinct and complementary, covering different aspects of the user's request.
        - Only include as many sub-queries as are truly necessary to fully answer the user query. A simple query needs just one sub-query.
        - Sub-queries should NOT be dependent on each other; they will be executed independently, in parallel.
        - The sub-queries should be able to be answered without relying on the results of other sub-queries.
        - Each sub-query is answered by exactly one API call, so ask for one fact at a time: one city, one date, one ticker, or one calculation. Comparing two cities takes two sub-queries; covering three days takes three.
        - Each sub-query must stand on its own: repeat the full date, place name, or ticker from the user query in every sub-query, copied exactly.
        - Output only the tagged sub-queries.
        """
        return prompt
        ### TODO: YOUR CODE ENDS HERE

    def _get_sub_queries(self, query: str, max_sub_queries: int = 4) -> List[str]:
        """Helper function to break down a complex user query into smaller subqueries."""

        decomposition_response = None
        # HINT: Only two things happen here: build the prompt with
        # `_get_query_decomposition_prompt` above, then send it with `self.generate`.
        # Pass the decomposition model chosen in `__init__` rather than letting `generate`
        # Leave the reply as the raw text it comes back as: the code below is what reads
        # the sub-queries out of the tags and caps how many are kept.
        ### TODO: YOUR CODE STARTS HERE
        prompt = self._get_query_decomposition_prompt(query)
        decomposition_response = self.generate(prompt, model=self.decomposition_model)
        ### TODO: YOUR CODE ENDS HERE

        if decomposition_response is None:
            return []
        sub_queries = [q.strip() for q in decomposition_response.split("<sub-query>") if "</sub-query>" in q]
        sub_queries = [q.split("</sub-query>")[0].strip() for q in sub_queries]
        sub_queries = [q for q in sub_queries if q][:max_sub_queries]
        return sub_queries

    
    def decompose_query(self, query: str, max_sub_queries: int = 4) -> List[Dict[str, Any]]:
        """Decomposes a query into independent, more manageable sub-queries that are executed in parallel via the API manager.

        Args:
            query (str): The user's original query.
            max_sub_queries (int): The maximum number of sub-queries to generate.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each contains the
            sub-query, the API used to answer the sub-query, parameters, results, and any errors.
        """

        sub_queries = self._get_sub_queries(query, max_sub_queries=max_sub_queries)
        # No sub-queries means the decomposition call failed or returned no
        # <sub-query> tags; ThreadPoolExecutor rejects max_workers=0.
        if not sub_queries:
            return []
        with ThreadPoolExecutor(max_workers=len(sub_queries)) as executor:
            # The sub-queries are independent, so route them all at once.
            sub_query_results = list(executor.map(
                lambda q: self.api_manager.route_query(q),
                sub_queries
            ))
        # Each step carries the API and parameters alongside the results, and an error
        # key when routing, parameter parsing, or the API call itself failed.
        return [
            _step_result(sub_query, sub_query_result)
            for sub_query, sub_query_result in zip(sub_queries, sub_query_results)
        ]

    def _get_synthesis_prompt(self, query: str, decomposed_queries: Sequence[Dict[str, Any]] = ()) -> str:
        """
        Constructs a prompt for an LLM to synthesize a final response to the user's query, using the API results of the decomposed sub-queries.
        """

        decomposed_queries_results_str = ""

        # HINT: `decomposed_queries` is what `decompose_query` handed back: one dictionary
        # per sub-query, holding the sub-query, the API used, its parameters, and the results.
        # The model reading this prompt never saw those API calls, so the prompt has to
        # carry both the original query and the gathered results.
        # Label each piece of evidence so the model can tell the results apart, and leave
        # out any step that came back with an `error` key, which has nothing to contribute.
        # Decomposition can also come back empty, so this should still produce a sensible
        # prompt when there are no results to attach.
        ### TODO: YOUR CODE STARTS HERE
        # Failed steps carry no usable evidence (and possibly stale data), so drop them.
        successful = [step for step in decomposed_queries if "error" not in step]
        num_failed = len(decomposed_queries) - len(successful)

        for i, step in enumerate(successful, 1):
            decomposed_queries_results_str += (
                f"[Result {i}]\n"
                f"Sub-query: {step.get('sub_query')}\n"
                f"Tool: {step.get('api')} with parameters {step.get('params')}\n"
                f"Result: {_summarize_results(step.get('results'))}\n\n"
            )

        prompt = f"Your task is to answer the following query: {query}\n"
        if decomposed_queries_results_str:
            prompt += (
                f"\nYou are also provided with decomposed sub-queries and their search results:\n"
                f"{decomposed_queries_results_str}"
                "Generate a response to the query based on the decomposed sub-queries."
            )
            if num_failed:
                # Say that evidence is missing, without passing the failed data along.
                prompt += (
                    f" Note that {num_failed} other sub-quer{'y' if num_failed == 1 else 'ies'} "
                    "failed and returned no data, so some information may be missing."
                )
        else:
            prompt += (
                "\nNo tool results are available for this query. Answer from your own "
                "knowledge, and say so if you are not sure."
            )
        prompt += " Be concise, and clearly state your final answer at the end of the response."
        return prompt
        ### TODO: YOUR CODE ENDS HERE

    def decompose_and_fuse(self, query: str) -> str:
        """
        Decomposes a user query into independent sub-queries for API execution, then synthesizes the resulting outputs into a single, coherent response by prompting multiple models and fusing their generated answers.
        """
        # HINT: Three stages, and the first one is already built above.
        # 1. `decompose_query` gathers the API evidence and `_get_synthesis_prompt` turns it
        #    into a prompt, so there is no new prompt to write for this stage.
        # 2. Sample: send that one synthesis prompt to every model in
        #    `self.fusion_sample_models` and collect their answers. The variety that makes
        #    fusion worthwhile comes from asking different models rather than from varying
        #    the prompt, and `generate` already samples at a non-zero temperature.
        # 3. Fuse: write a second prompt showing the original query alongside those
        #    collected answers, and send it to `self.fusion_model`. Its reply is what this
        #    method returns, and what `evaluate_qa` grades.
        # prompt_help.md has a prompt suggestion for the fusion call.
        ### TODO: YOUR CODE STARTS HERE
        # Stage 1: gather the API evidence and turn it into one synthesis prompt.
        decomposed = self.decompose_query(query)
        synthesis_prompt = self._get_synthesis_prompt(query, decomposed)

        # Stage 2: sample. Same prompt to every model; the variety comes from the models.
        samples = []
        for sample_model in self.fusion_sample_models:
            answer = self.generate(synthesis_prompt, model=sample_model)
            if answer:  # None means this model failed; fuse whatever did come back.
                samples.append(answer)

        if not samples:
            # Every sampler failed: have the fusion model answer the synthesis prompt itself.
            fallback = self.generate(synthesis_prompt, model=self.fusion_model)
            return fallback or "Error: no model produced a response."

        # Stage 3: fuse the sampled answers into one.
        responses_str = "\n\n".join(
            f"Response {i}:\n{sample}" for i, sample in enumerate(samples, 1)
        )
        fusion_prompt = (
            f"Your task is to answer the following query: {query}\n"
            f"You are also provided with multiple responses to the query, each written by a "
            f"different model from the same tool results:\n\n{responses_str}\n\n"
            "Based on the responses, generate a concise and accurate response to the query. "
            "Where the responses agree, keep that answer. Where they disagree, prefer the one "
            "backed by specific data from the tool results, and never average conflicting numbers. "
            "Clearly state your final answer at the end of the response."
        )
        fused = self.generate(fusion_prompt, model=self.fusion_model)
        # If the fusion call fails, a sampled answer is still better than nothing.
        return fused if fused else samples[0]
        ### TODO: YOUR CODE ENDS HERE

    def _route_with_fallback(self, sub_query: str) -> Dict[str, Any]:
        """Part 3 component: routes a sub-query, retrying a failed stock lookup as a web search.

        Polygon's free plan refuses dates more than about two years back and allows only
        5 calls a minute, so a stock lookup can fail even with a correct ticker and date.
        Price tables for those days are usually one web search away.
        """
        result = self.api_manager.route_query(sub_query)
        search = getattr(self.api_manager, "tavily_search", None)
        if "error" not in result or result.get("api_used") != "get_stock_data" or not callable(search):
            return result

        hits = search(search_query=sub_query, num_results=3)
        if any(isinstance(hit, dict) and hit.get("error") for hit in hits):
            return result  # The search failed too; report the original stock error.
        print(f"  [fallback] get_stock_data failed; answered '{sub_query}' with a web search")
        return {
            "results": hits,
            "api_used": "tavily_search",
            "params": {
                "search_query": sub_query,
                "note": f"web search used because get_stock_data failed: {result['error'][:120]}",
            },
        }

    def _get_iterative_refinement_prompt(self, original_query: str, history: List[Dict[str, Any]]) -> str:
        """
        Helper function to generate the prompt for the iterative refinement model.
        """

        history_str = ""
        for i, item in enumerate(history):
            history_str += f"Step {i+1}:\n"
            history_str += f"Sub-query: {item['sub_query']}\n"
            history_str += f"API: {item['api']}\n"
            history_str += f"Params: {item['params']}\n"
            history_str += f"Results: {_summarize_results(item['results'])}\n"
            if "error" in item:
                history_str += f"Error: {item['error']}\n\n"
            history_str += "\n"

        prompt = f"""
        You are an expert reasoning agent skilled at decomposing complex questions into clear, sequential sub-queries.

        Your objective is to answer the original user query:
        "{original_query}"

        You have access to the following history of sub-queries and their outcomes:
        {history_str if history else "No sub-queries have been executed yet."}

        Your task is to decide the next best action. You can take **exactly one** of the following actions:

        1. **<sub-query>...</sub-query>** — Use this if you need to gather more information before forming the final answer (for example, a previous sub-query failed, returned incomplete data, or raised new questions). The sub-query should be expressed in natural language and represent a single request for information.
        2. **<final_answer>...</final_answer>** — Use this if you have enough information to answer the user's question.

        Guidelines:
        - Output *exactly one* of the above tags — nothing else.
        - Use sub-queries only when *absolutely necessary* for answering the user's query, whether computing intermediate values or gathering additional information.
        - If you do use a sub-query, be concise and direct, and feel free to use intermediate information from the history when specifying the new sub-query (if appropriate).
        - Each sub-query is answered by *one* API call with *one* set of parameters, so ask for exactly one fact at a time: one city, one date, one ticker, or one calculation. A sub-query asking about two cities or three dates will only return the first one.
        - Never do arithmetic yourself. Issue a sub-query for *every* calculation, including simple ones like division or a percentage, and take the number from the result rather than estimating it.
        - Express a calculation as a single straight-forward operation/equation with the numbers substituted in, e.g. "1 / 0.0792006" rather than "the reciprocal of the previous result".
        - Copy dates, tickers, and place names exactly as they appear in the original query. Do not substitute a nearby date.
        """
        return prompt
        

    def iterative_refine(self, query: str, max_iterations: int = 3) -> str:
        """
        Sequentially generates and executes natural language sub-queries to answer a complex query. At each step, the model can either issue a new sub-query (e.g. if additional information is needed, or if a prior sub-query failed), or return the final answer if it has enough information.
        """
        history = []
        for i in range(max_iterations):

            # HINT: Each pass through the loop is two moves: build this step's prompt, then ask
            # the model what to do next. The code below reads the model's choice, runs any
            # sub-query through the API manager, and records it in `history` for the next pass.
            # `_get_iterative_refinement_prompt` above writes the prompt for you; give it the
            # original query, never a sub-query, plus everything gathered in `history` so far --
            # that history is what makes this iterative, since without it every pass would
            # repeat the same first step.
            # Use the refinement model chosen in `__init__` rather than `generate`'s cheaper
            # default: deciding whether to answer or keep digging is the reasoning step here.
            # Leave the reply as raw text, since the tags are parsed below, and consider
            # printing the history each pass -- it is how you see where a wrong answer began,
            # and `_summarize_results` keeps the printed search output readable.
            ### TODO: YOUR CODE STARTS HERE
            if history:
                # Print the step that just finished, one compact line, to trace wrong answers.
                last = history[-1]
                outcome = f"ERROR {last['error']}" if "error" in last else _summarize_results(last["results"])
                print(f"  [step {len(history)}] {last['sub_query']} -> {last['api']} {last['params']} -> {str(outcome)[:200]}")

            # Always the ORIGINAL query plus everything gathered so far.
            prompt = self._get_iterative_refinement_prompt(query, history)
            # Two rules for the final answer, added after the full-dataset run returned
            # "349.6 * 1.112" (never evaluated) and "18.8%" (asked to the nearest percent).
            prompt += """
        - The final answer must be a finished value: never put an unevaluated expression such as "a * b" inside <final_answer>; issue a calculation sub-query first.
        - Give the final answer in exactly the form the query asks for, applying any rounding, units, or format it specifies (for example, "to the nearest percent" means a whole-number percentage).
        """
            response = self.generate(prompt, model=self.iterative_refinement_model)
            ### TODO: YOUR CODE ENDS HERE

            if response is None:
                # Spend the remaining iterations retrying rather than aborting.
                continue

            if "<final_answer>" in response:
                # If the model provides a final answer, extract and return it
                final_answer = response.split("<final_answer>")[1].split("</final_answer>")[0].strip()
                return final_answer

            if "<sub-query>" in response:
                # If the model provides a sub-query, extract and execute it
                sub_query = response.split("<sub-query>")[1].split("</sub-query>")[0].strip()
                
                # Use route_query to handle the natural language sub-query
                # (Part 3: through a wrapper that retries failed stock lookups as web searches)
                result = self._route_with_fallback(sub_query)

                # Add the result of the step to the history for the next iteration
                history.append(_step_result(sub_query, result))
            else:
                # If the model's output is malformed, return an error
                return f"Error: Model did not produce a valid action in iteration {i+1}. Last response: {response}"
        
        # If the loop finishes without a final answer, return an error
        return "Error: Maximum iterations reached without a final answer."

    def run_pipeline(self, query: str) -> str:
        """
        Runs the full agentic pipeline for a given query.
        """
        # Questions spanning three days or two cities need one iteration per API
        # call plus one to answer, and a failed sub-query costs an iteration too.
        # You can use the `max_iterations` parameter to control the maximum number of iterations.
        ### TODO: YOUR CODE STARTS HERE
        # Iterative refinement adapts to the question: one step for a lookup, several for
        # multi-hop questions (three days of weather = 3 calls + 1 to answer). The budget of 8
        # leaves room for failed sub-queries, which cost an iteration each.
        answer = self.iterative_refine(query, max_iterations=8)
        if answer.startswith("Error:"):
            # Refinement ran out of steps or produced malformed output: fall back to the
            # parallel pipeline rather than hand the grader an error message.
            print("  [run_pipeline] refinement gave no answer; falling back to decompose_and_fuse")
            answer = self.decompose_and_fuse(query)
        return answer
        ### TODO: YOUR CODE ENDS HERE