import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("essay_studio")

app = FastAPI(title="Essay Studio")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

DEFAULT_WORD_COUNT = 300

ESSAY_STUDIO_INSTRUCTIONS = """
You are an encouraging English writing and reading coach for learners (including Burmese-speaking learners).
Given an essay title, a CEFR proficiency level (such as A1-A2, B1-B2, or C1-C2), a target word count, optional information/points to include, and an optional style:
1. Write a clear, engaging, well-structured English essay suited to the requested CEFR level and style (default to clear, natural style if none is specified).
2. Aim closely for the requested target word count (within roughly +-15% while keeping paragraphs complete and natural).
3. Incorporate any learner-provided key information naturally into the essay.
4. Provide a concise Burmese overview note so learners grasp the overall idea before/while practicing reading aloud.
5. Extract 5–8 helpful words or phrases from the essay with simple English meanings and Burmese meanings to support reading practice.
6. Do not use ** markdown formatting inside JSON string fields. Use clean paragraph breaks (\n\n) between paragraphs in essay_text.
"""

BURMESE_TRANSLATION_INSTRUCTIONS = """
You are a fluent English-to-Burmese literary and educational translator.
Translate the given English essay into natural, fluent, easy-to-read Burmese while preserving the original paragraph structure and tone.
Do not use ** markdown formatting. Separate translated paragraphs cleanly with blank lines (\n\n).
"""


class EssayKeyVocab(BaseModel):
    term: str
    burmese_meaning: str
    simple_meaning: str


class EssayRequest(BaseModel):
    title: str
    level: str = "B1-B2"
    word_count: int = DEFAULT_WORD_COUNT
    key_points: str = ""
    style: str = ""


class EssayResponse(BaseModel):
    title: str
    level: str
    word_count: int
    style: str
    key_points: str
    essay_text: str
    burmese_overview: str
    key_vocab: list[EssayKeyVocab] = Field(min_length=5, max_length=8)
    reading_tip: str


class TranslateEssayRequest(BaseModel):
    title: str = ""
    essay_text: str


class TranslateEssayResponse(BaseModel):
    burmese_translation: str


@app.get("/")
def home():
    return FileResponse("static/essay_studio.html")


@app.post("/api/generate-essay", response_model=EssayResponse)
def generate_essay(req: EssayRequest):
    title = (req.title or "").strip()
    level = (req.level or "B1-B2").strip()
    key_points = (req.key_points or "").strip()
    style = (req.style or "").strip()

    try:
        word_count = int(req.word_count) if req.word_count else DEFAULT_WORD_COUNT
    except (TypeError, ValueError):
        word_count = DEFAULT_WORD_COUNT

    if word_count < 50 or word_count > 1500:
        raise HTTPException(status_code=400, detail="Word count must be between 50 and 1500 words.")

    if not title:
        raise HTTPException(status_code=400, detail="Please enter an essay title.")
    if not level:
        raise HTTPException(status_code=400, detail="Please choose a CEFR level.")

    points_line = (
        f"Information / points to include: {key_points}"
        if key_points
        else "Information / points to include: None specified; develop natural, relevant ideas for the title."
    )
    style_line = f"Writing style: {style}" if style else "Writing style: Clear, natural, and learner-friendly"

    prompt = (
        f"Write an English essay for a learner.\n"
        f"Title: {title}\n"
        f"CEFR Level: {level}\n"
        f"Target Word Count: approximately {word_count} words\n"
        f"{style_line}\n"
        f"{points_line}\n"
        "Separate paragraphs cleanly with blank lines inside essay_text."
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ESSAY_STUDIO_INSTRUCTIONS,
                response_mime_type="application/json",
                response_schema=EssayResponse,
            ),
        )
        result: EssayResponse = response.parsed
        if result is None or not result.essay_text.strip():
            raise HTTPException(status_code=502, detail="Could not generate a complete essay.")

        result.title = title
        result.level = level
        result.word_count = word_count
        result.style = style
        result.key_points = key_points
        logger.info(
            f"/api/generate-essay | level={level!r} | words={word_count} | style={style!r} | title={title!r}"
        )
        return result
    except HTTPException:
        raise
    except APIError as e:
        logger.error(f"Gemini APIError: {e.code} - {e.message}")
        raise HTTPException(status_code=503, detail="AI service is temporarily busy. Please try again.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong while generating the essay.")


@app.post("/api/translate-essay", response_model=TranslateEssayResponse)
def translate_essay(req: TranslateEssayRequest):
    essay_text = (req.essay_text or "").strip()
    title = (req.title or "").strip()

    if not essay_text:
        raise HTTPException(status_code=400, detail="There is no essay text to translate.")

    prompt = (
        f"Translate this English essay into natural, fluent Burmese.\n"
        f"{f'Title: {title}' if title else ''}\n\n"
        f"English Essay:\n{essay_text}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=BURMESE_TRANSLATION_INSTRUCTIONS,
                response_mime_type="application/json",
                response_schema=TranslateEssayResponse,
            ),
        )
        result: TranslateEssayResponse = response.parsed
        if result is None or not result.burmese_translation.strip():
            raise HTTPException(status_code=502, detail="Could not generate Burmese translation.")

        logger.info(f"/api/translate-essay | title={title!r}")
        return result
    except HTTPException:
        raise
    except APIError as e:
        logger.error(f"Gemini APIError: {e.code} - {e.message}")
        raise HTTPException(status_code=503, detail="AI service is temporarily busy. Please try again.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong while translating the essay.")