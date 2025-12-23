from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import markdown

from query_engine import search
from gemini_llm import ask_gemini

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "answer": None,
            "question": ""
        }
    )


@app.post("/", response_class=HTMLResponse)
async def ask(request: Request):
    form = await request.form()
    question = form.get("question")

    excel_hits, pdf_hits = search(question)
    raw_answer = ask_gemini(question, excel_hits, pdf_hits)

    # Markdown → HTML
    answer = markdown.markdown(
        raw_answer,
        extensions=["extra", "nl2br"]
    )

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "answer": answer,
            "question": question
        }
    )
