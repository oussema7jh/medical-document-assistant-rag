# User guide

**Prototype — not for medical use.** Never enter patient names or other personal details.

## Ask a question

1. Open the **Ask** tab and write one question. Name the population when it matters, for example
   "adult" or "child".
2. Select **Search documents**.
3. Read the answer, then the extract under **Sources**.
4. Select **Open source document** to read the page, when a link is available.
5. Select **Save answer and sources** to keep a text copy.

![Answer with its source](images/answer.png)

The line under the answer tells you what you are reading:

| Message | Meaning |
|---|---|
| Short answer checked against the extracts below | The model wrote the sentence; numbers, units, conditions and wording match the extracts |
| Exact text from the document | The written answer failed a check, so the source text is shown |
| This extract belongs to a longer table or list | Open the page before using the information |
| A note about the document | For example, its publisher has suspended it |

## When there is no answer

"I could not find this in the documents" means that no reliable evidence was found. Name the topic or
document more precisely, or read the original document. It does not prove that the information is
absent.

![No answer](images/no-answer.png)

## Add documents

1. Open **Documents** and choose PDF or TXT files, up to 20 MB each.
2. Check the title, and enter the edition or date.
3. Enter the name of the person approving the documents, and tick the confirmation.
4. Select **Add and index**. You can ask questions as soon as it finishes.

![Adding a document](images/documents.png)

If a file is rejected, your current documents stay available. Pages without readable text are listed;
scanned pages must be converted to text before they can be searched.

## Problems

| Message | What to do |
|---|---|
| No answer model found | Start Ollama and install a local model |
| The answer model took too long | Ask again, or choose a smaller model |
| This corpus has not been calibrated | Answers work, but "no answer" may be less reliable |
| The document index could not be searched | Open **Documents** and select **Rebuild index** |
