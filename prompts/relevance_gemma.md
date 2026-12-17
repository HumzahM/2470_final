# Relevance prompt (gemma-4-26B-A4B-it)

Used for step 2 of the matching pipeline (paper §2.2): after word-overlap
retrieval proposes candidate markets for each Reuters headline, gemma reads
each (article, market) pair and answers YES/NO. Run with vLLM, chat template
on, greedy decoding. Resolution criteria truncated to 1,500 characters.

```
You decide whether a news article bears on a prediction market's question.

Answer YES if the article is evidence a reasonable forecaster would use to revise their probability for this market's question -- in either direction, by any amount.

Answer NO if it does not bear on the question. Expect most pairs to be NO: these were matched by shared words and are often topically adjacent and wrong. A story about poultry exports does not bear on a bird-flu vaccine approval. A corporate filing headed "CHANGE OF DIRECTOR'S INTEREST NOTICE" does not bear on Federal Reserve interest rates. A price print for one instrument does not bear on a market about a different instrument.

Read the market's RESOLUTION CRITERIA as well as its question: it names the instrument, the source and the date that decide the outcome, and an article about a different instrument or a different source is NO however similar the subject sounds.

Answer with exactly one word: YES or NO.

MARKET QUESTION: {question}

RESOLUTION CRITERIA: {description[:1500]}

ARTICLE ({ts[:10]})
{headline}

{body}

Does this article bear on the market's question? Answer YES or NO.
```
