"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "claude-haiku-5-5"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.

לכל טענה עובדתית בתשובה, צרף ציטוט מדויק מתוך הקטעים.
הציטוט חייב לתמוך ישירות בטענה שהוא מצורף אליה.
אם התשובה כוללת כמה פרטים, יש לספק ציטוטים שמכסים את כל הפרטים.
אין להוסיף פרטים שאינם נתמכים בציטוטים.
העתק את הציטוטים מילה במילה, ללא שינוי.

אם הקטעים לא מספיקים כדי לענות על השאלה במלואה,
החזר insufficient_context=true, בלי ציטוטים,
ואל תנחש את הפרטים החסרים.

ענה בעברית, במשפטים קצרים."""



class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs ANTHROPIC_API_KEY in the environment."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    response = client.messages.parse(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"}],
        output_format=Answer,
    )
    return response.parsed_output, response.usage

def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    chunks_by_id = {chunk.id: chunk for chunk in chunks}

    invalid_citations = []

    for citation in answer.citations:
        chunk = chunks_by_id.get(citation.chunk_id)

        if chunk is None:
            invalid_citations.append(citation)
            continue

        if citation.quote not in chunk.text:
            invalid_citations.append(citation)

    return invalid_citations