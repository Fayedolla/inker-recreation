"""Verified prompt templates transcribed from the INKER paper (Zhou et al., IPM 2026).

Sources:
- Fig. 3 (p. 6) & Fig. D.6 (p. 19): External knowledge query formulation prompt (IE-KQF, Eq. 4).
- Fig. 4 (p. 7): Truncation point continual generation template.
- Figs. D.2-D.5 (p. 17-19): Dataset-specific few-shot QA examples.

Paper discrepancy note:
- Table A.1 (p. 13) lists `#Examples = 6` across all four datasets, whereas Appendix D
  prints 4 (NQ, Fig. D.2), 5 (2WikiMultihopQA, Fig. D.3), 5 (HotpotQA, Fig. D.4), and
  5 (StrategyQA, Fig. D.5) verbatim examples. We transcribe Appendix D verbatim.
"""

from __future__ import annotations

EXTERNAL_KNOWLEDGE_FEW_SHOT_EXAMPLES = """Question: where is the Danube?
Information: The Danube is Europe's second-longest river, flowing through Central and Eastern Europe, from Germany to the Black Sea.
To locate the Danube precisely, geographical knowledge or a map of Europe highlighting rivers is necessary.
Question: what is the number one formula one car?
Information: Formula One (F1) is the highest class of international automobile racing competition held by the FIA.
To know the best car, you have to look at the race records.
Question: which movie did Michael Winder write?
Information: Michael Winder is a screenwriter involved in the film industry, potentially credited with writing one or more movies.
To identify the movie(s) Michael Winder wrote, access to a film database or filmography reference is needed.
Question: who's the director of Predators?
Information: "Predators" is a film, and like all films, it has a director responsible for overseeing the creative aspects of the production.
To identify the director of "Predators," one needs access to movie databases, film credits, or industry knowledge about this specific film."""

# Exact Fig. 3 (p. 6) + Fig. D.6 (p. 19) template
EXTERNAL_KNOWLEDGE_PROMPT_TEMPLATE = """By following the requirements, write 2 steps related to the Query and answer in the same format as the example.
Requirements:
1. In step1, generate the contextual background from the existing query is extracted.
2. In step2, generate what information is needed to solve the question.

Here are examples:
{examples}

Please follow the example to output:
Query:{question}
Information:"""

# Exact Fig. 4 (p. 7) template + clean base-model Answer: cue (no prefix duplication)
TRUNCATION_POINT_ANSWER_TEMPLATE = """{examples}
Question: {question}
Context:{prefix}
{retrieved_docs}
Answer in the same format as before.
Answer:"""

DATASET_FEW_SHOT_EXAMPLES: dict[str, str] = {
    # Fig. D.2 (p. 17)
    "nq": """Question: Nobody Loves You was written by John Lennon and released on what album that was issued by Apple Records, and was written, recorded, and released during his 18 month separation from Yoko Ono?
Answer: The album issued by Apple Records, and written, recorded, and released during John Lennon's 18 month separation from Yoko Ono is Walls and Bridges.
Nobody Loves You was written by John Lennon on Walls and Bridges album.
So the answer is Walls and Bridges.
Question: What is known as the Kingdom and has National Route 13 stretching towards its border?
Answer: Cambodia is officially known as the Kingdom of Cambodia.
National Route 13 stretches towards the border to Cambodia.
So the answer is Cambodia.
Question: Jeremy Theobald and Christopher Nolan share what profession?
Answer: Jeremy Theobald is an actor and producer.
Christopher Nolan is a director, producer, and screenwriter.
Therefore, they both share the profession of being a producer.
So the answer is producer.
Question: What film directed by Brian Patrick Butler was inspired by a film directed by F.W. Murnau?
Answer: Brian Patrick Butler directed the film The Phantom Hour.
The Phantom Hour was inspired by the films such as Nosferatu and The Cabinet of Dr. Caligari.
Of these, Nosferatu was directed by F.W. Murnau.
So the answer is The Phantom Hour.""",
    # Fig. D.3 (p. 18)
    "2wikimultihopqa": """Question: Where did the director of film Hypocrite (ilm) die?
Answer: The film Hypocrite was directed by Miguel Morayta.
Miguel Morayta died on 19 June 2013.
So the answer is 19 June 2013.
Question: Are both Kurram Garhi and Trojkrsti located in the same country?
Answer: Kurram Garhi is located in the country of Pakistan.
Trojkrsti is located in the country of Republic of Macedonia.
Thus, they are not in the same country.
So the answer is no.
Question: Do the director of film Coolie No. 1 (1995 Film) and the director of film The Sensational Trial have the same nationality?
Answer: Coolie No. 1 (1995 film) was directed by David Dhawan.
The Sensational Trial was directed by Karl Freund.
David Dhawan's nationality is Indian.
Karl Freund's nationality is German.
Thus, they do not have the same nationality.
So the answer is no.
Question: Who is Boraqchin (Wife Of Ögedei)'s father-in-law?
Answer: Boraqchin is married to Ögedei Khan.
Ögedei Khan's father is Genghis Khan.
Thus, Boraqchin's father-in-law is Genghis Khan.
So the answer is Genghis Khan.
Question: Who was born first out of Martin Hodge and Ivania Martinich?
Answer: Martin Hodge was born on 4 February 1959.
Ivania Martinich was born on 25 July 1995.
Thus, 4 February 1959 is earlier than 25 July 1995 and Martin Hodge was born first.
So the answer is Martin Hodge.""",
    # Fig. D.4 (p. 18)
    "hotpotqa": """Question: How many episodes were in the South Korean television series in which Ryu Hye-young played Bo-ra?
Answer: The South Korean television series in which Ryu Hye-young played Bo-ra is Reply 1988.
The number of episodes Reply 1988 has is 20.
So the answer is 20.
Question: Were Lonny and Allure both founded in the 1990s?
Answer: Lonny (magazine) was founded in 2009.
Allure (magazine) was founded in 1991.
Thus, of the two, only Allure was founded in the 1990s.
So the answer is no.
Question: Vertical Limit stars which actor who also played astronaut Alan Shepard in The Right Stuff?
Answer: The actor who played astronaut Alan Shepard in The Right Stuff is Scott Glenn.
The movie Vertical Limit also starred Scott Glenn.
So the answer is Scott Glenn.
Question: What was the 2014 population of the city where Lake Wales Medical Center is located?
Answer: Lake Wales Medical Center is located in the city of Lake Wales, Polk County, Florida.
The population of Lake Wales in 2014 was 15,140.
So the answer is 15,140.
Question: Who was born first? Jan de Bont or Raoul Walsh?
Answer: Jan de Bont was born on 22 October 1943.
Raoul Walsh was born on March 11, 1887.
Thus, Raoul Walsh was born first.
So the answer is Raoul Walsh.""",
    # Fig. D.5 (p. 19)
    "strategyqa": """Question: Do hamsters provide food for any animals?
Answer: Hamsters are prey animals.
Prey are food for predators.
Thus, hamsters provide food for some animals.
So the answer is yes.
Question: Could Brooke Shields succeed at University of Pennsylvania?
Answer: Brooke Shields went to Princeton University.
Princeton University is about as academically rigorous as the University of Pennsylvania.
Thus, Brooke Shields could also succeed at the University of Pennsylvania.
So the answer is yes.
Question: Hydrogen's atomic number squared exceeds number of Spice Girls?
Answer: Hydrogen has an atomic number of 1.
1 squared is 1.
There are 5 Spice Girls.
Thus, Hydrogen's atomic number squared is less than 5.
So the answer is no.
Question: Is it common to see frost during some college commencements?
Answer: College commencement ceremonies can happen in December, May, and June.
December is in the winter, so there can be frost.
Thus, there could be frost at some commencements.
So the answer is yes.
Question: Could a llama birth twice during War in Vietnam (1945-46)?
Answer: The War in Vietnam was 6 months.
The gestation period for a llama is 11 months, which is more than 6 months.
Thus, a llama could not give birth twice during the War in Vietnam.
So the answer is no.""",
}


def get_dataset_examples(dataset_name: str) -> str:
    """Return the paper's few-shot prompt examples for a given dataset."""
    key = dataset_name.lower()
    if key not in DATASET_FEW_SHOT_EXAMPLES:
        supported = ", ".join(sorted(DATASET_FEW_SHOT_EXAMPLES.keys()))
        raise KeyError(f"Unsupported dataset '{dataset_name}'. Supported: {supported}")
    return DATASET_FEW_SHOT_EXAMPLES[key]


def format_initial_qa_prompt(dataset_name: str, question: str) -> str:
    """Format the initial QA prompt using the dataset's few-shot examples."""
    examples = get_dataset_examples(dataset_name)
    return f"{examples}\nQuestion: {question}\nAnswer:"


def format_external_knowledge_prompt(question: str) -> str:
    """Format the IE-KQF external knowledge extraction prompt (Fig. 3 + Fig. D.6)."""
    return EXTERNAL_KNOWLEDGE_PROMPT_TEMPLATE.format(
        examples=EXTERNAL_KNOWLEDGE_FEW_SHOT_EXAMPLES,
        question=question,
    )


def format_truncation_continuation_prompt(
    dataset_name: str,
    question: str,
    prefix: str,
    retrieved_docs: list[str],
) -> str:
    """Format the continual generation prompt after truncation and retrieval (Fig. 4)."""
    examples = get_dataset_examples(dataset_name)
    docs_block = "\n".join(f"[{idx + 1}] {doc}" for idx, doc in enumerate(retrieved_docs))
    return TRUNCATION_POINT_ANSWER_TEMPLATE.format(
        examples=examples,
        question=question,
        prefix=prefix,
        retrieved_docs=docs_block,
    )


def format_inker_plus_grounded_prompt(
    dataset_name: str,
    question: str,
    retrieved_docs: list[str],
) -> str:
    """Format grounded regeneration prompt for INKER++ (compatible with base & chat LLMs).

    Uses the exact same few-shot `Documents: ... Answer:` structure as Standard RAG so
    base completion models (like Mistral-7B-v0.1) reliably follow the reasoning format
    and do not stay anchored to an ungrounded pre-retrieval prefix.
    """
    examples = get_dataset_examples(dataset_name)
    docs_block = "\n".join(f"[{idx + 1}] {doc}" for idx, doc in enumerate(retrieved_docs))
    return (
        f"{examples}\n"
        f"Question: {question}\n"
        f"Documents:\n{docs_block}\n"
        f"Answer:"
    )
