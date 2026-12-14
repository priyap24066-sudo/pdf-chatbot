import io
import chromadb
import ollama
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from pypdf import PdfReader

app = FastAPI()

CHAT_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"

db = chromadb.Client()
state = {"has_pdf": False}


class ChatRequest(BaseModel):
    messages: list[dict]


def split_text(text, size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    reader = PdfReader(io.BytesIO(file.file.read()))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)

    if not text.strip():
        return {"ok": False, "message": "PDF-la text illa (scanned image-ah irukkalaam)."}

    chunks = split_text(text)

    try:
        db.delete_collection("pdf")
    except Exception:
        pass
    col = db.create_collection("pdf")

    for i in range(0, len(chunks), 16):
        batch = chunks[i:i + 16]
        embeddings = ollama.embed(model=EMBED_MODEL, input=batch)["embeddings"]
        col.add(
            ids=[f"c{i + j}" for j in range(len(batch))],
            documents=batch,
            embeddings=embeddings,
        )

    state["has_pdf"] = True
    return {
        "ok": True,
        "message": f"{file.filename} ready: {len(reader.pages)} pages, {len(chunks)} chunks",
    }


@app.post("/chat")
def chat(req: ChatRequest):
    question = req.messages[-1]["content"]

    if state["has_pdf"]:
        col = db.get_collection("pdf")
        q_emb = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"]

        n = min(5, col.count())
        result = col.query(query_embeddings=q_emb, n_results=n)
        context = "\n\n---\n\n".join(result["documents"][0])

        system_text = (
            "You are a helpful assistant. Answer ONLY using the context below "
            "from the user's PDF. If the answer is not in the context, say "
            "'I could not find that in the PDF.' Keep answers short and clear. "
            "If the user is just chatting (like 'thanks', 'perfect', 'ok'), "
            "reply politely in one short sentence and do not share PDF details.\n\n"
            f"CONTEXT:\n{context}"
        )
    else:
        system_text = "You are a helpful assistant. Keep answers short and clear."

    messages = [{"role": "system", "content": system_text}] + req.messages

    def generate():
        stream = ollama.chat(model=CHAT_MODEL, messages=messages, stream=True)
        for chunk in stream:
            yield chunk["message"]["content"]

    return StreamingResponse(generate(), media_type="text/plain")