"""
NutriChat: FastAPI backend (demo)

Run (from the folder containing main.py):
    uvicorn server:app --reload --port 8000
Then open http://localhost:8000
"""
import base64
import io
import os
import tempfile
from pathlib import Path
from typing import List, Literal, Optional

# Use gemma3:4b for both vision and text (set BEFORE importing main)
os.environ.setdefault("VISION_MODEL", "gemma3:4b")
os.environ.setdefault("TEXT_MODEL", "gemma3:4b")

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from langgraph.graph import END, START, StateGraph
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

# Reuse the agents/nodes you already have in main.py
from main import (
    State,
    agent_describe,
    agent_direct,
    agent_skeptic,
    ask,
    consensus,
    health as health_node,
    nutrition as nutrition_node,
    preprocess,
    text_llm,
    vision_llm,
)

BASE_DIR = Path(__file__).parent
app = FastAPI(title="NutriChat")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",  # add your frontend dev port if different
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------
# Detection graph = main.py's agents, stopping after consensus so the user
# can confirm/correct BEFORE nutrition is computed (human-in-the-loop).
# --------------------------------------------------------------------------
def build_detect_graph():
    g = StateGraph(State)
    g.add_node("preprocess", preprocess)
    g.add_node("consensus", consensus)
    agents = {"agent_direct": agent_direct,
              "agent_describe": agent_describe,
              "agent_skeptic": agent_skeptic}
    g.add_edge(START, "preprocess")
    for name, fn in agents.items():
        g.add_node(name, fn)
        g.add_edge("preprocess", name)
    g.add_edge(list(agents), "consensus")
    g.add_edge("consensus", END)
    return g.compile()


DETECT_GRAPH = build_detect_graph()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def open_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not a valid image.")


def image_to_b64(img: Image.Image, side: int = 1280) -> str:
    img = img.copy()
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def llm_error(e: Exception) -> HTTPException:
    msg = str(e)
    if "Connection" in msg or "refused" in msg:
        msg = "Cannot reach Ollama. Is it running? (ollama serve) and did you run `ollama pull gemma3:4b`?"
    return HTTPException(500, msg)


# --------------------------------------------------------------------------
# Step 1: profile -> daily targets
# --------------------------------------------------------------------------
class Profile(BaseModel):
    age: int = Field(ge=10, le=100)
    sex: Literal["male", "female"]
    height_cm: float = Field(ge=100, le=250)
    weight_kg: float = Field(ge=25, le=300)
    activity: Literal["sedentary", "light", "moderate", "active"] = "light"
    goal: Literal["lose", "maintain", "gain"] = "maintain"
    conditions: List[str] = []   # diabetes | hypertension | cholesterol
    allergies: List[str] = []


ACTIVITY = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55, "active": 1.725}
GOAL_DELTA = {"lose": -500, "maintain": 0, "gain": 300}


@app.post("/api/profile")
def make_targets(p: Profile):
    # Mifflin-St Jeor equation
    bmr = 10 * p.weight_kg + 6.25 * p.height_cm - 5 * p.age + (5 if p.sex == "male" else -161)
    tdee = bmr * ACTIVITY[p.activity]
    floor = 1500 if p.sex == "male" else 1200
    target = max(round(tdee + GOAL_DELTA[p.goal]), floor)
    cond = {c.lower() for c in p.conditions}
    sugar_pct = 0.05 if "diabetes" in cond else 0.10
    fat_pct = 0.25 if "cholesterol" in cond else 0.30
    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "calories": target,
        "sugar_limit_g": round(target * sugar_pct / 4),
        "fat_limit_g": round(target * fat_pct / 9),
        "sodium_limit_mg": 1500 if "hypertension" in cond else 2000,
        "fiber_goal_g": 25,
        "bmi": round(p.weight_kg / ((p.height_cm / 100) ** 2), 1),
    }


# --------------------------------------------------------------------------
# Step 2/3: fruit mode (detect -> user confirms -> nutrition)
# --------------------------------------------------------------------------
@app.post("/api/detect")
def detect(file: UploadFile = File(...)):
    img = open_image(file.file.read())
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp, format="JPEG", quality=90)
            tmp_path = tmp.name
        out = DETECT_GRAPH.invoke({"image_path": tmp_path})
        return out["verdict"]
    except Exception as e:
        raise llm_error(e)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


class NameReq(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class Serving(BaseModel):
    serving_label: str = Field(description="e.g. '1 medium banana (118 g)'")
    serving_g: float = Field(description="Grams in that serving")


@app.post("/api/nutrition")
def get_nutrition(req: NameReq):
    name = req.name.strip().lower()
    try:
        n = nutrition_node({"verdict": {"name": name}})["nutrition"]
        s = ask(text_llm(), Serving,
                "You are a dietitian. Describe ONE typical serving of the food: a "
                "whole medium piece for large items, or 1 cup (chopped) for small "
                "or cut items. Give the realistic weight in grams.",
                f"Food: {name}")
    except Exception as e:
        raise llm_error(e)

    grams = s.serving_g if 5 <= s.serving_g <= 1000 else 100.0
    f = grams / 100
    r = lambda x: round(x * f, 1)
    return {
        "name": name,
        "serving_label": s.serving_label,
        "serving_g": grams,
        "per_100g": n,
        "per_serving": {
            "calories": r(n["calories_kcal_per_100g"]),
            "carbs_g": r(n["carbs_g"]),
            "protein_g": r(n["protein_g"]),
            "fat_g": r(n["fat_g"]),
            "fiber_g": r(n["fiber_g"]),
            "sugar_g": r(n["sugar_g"]),
            "sodium_mg": None,  # not tracked for fresh produce
        },
    }


class HealthReq(BaseModel):
    name: str
    nutrition: dict


@app.post("/api/health")
def get_health(req: HealthReq):
    try:
        return health_node({"verdict": {"name": req.name},
                            "nutrition": req.nutrition})["health"]
    except Exception as e:
        raise llm_error(e)


# --------------------------------------------------------------------------
# Label mode
# --------------------------------------------------------------------------
class LabelInfo(BaseModel):
    is_nutrition_label: bool = Field(description="True only if a nutrition facts label or ingredient list is clearly visible")
    product_name: str = Field(description="Product name, or 'Packaged food' if not visible")
    serving_size: str = Field(description="Serving size text, e.g. '1 pack (30 g)'")
    calories_kcal: float = Field(description="Calories PER SERVING; 0 if not shown")
    total_fat_g: float = Field(description="Total fat in grams per serving; 0 if not shown")
    sugar_g: float = Field(description="Total sugars in grams per serving; 0 if not shown")
    sodium_mg: float = Field(description="Sodium in MILLIGRAMS per serving; convert g to mg; 0 if not shown")
    allergens: List[str] = Field(description="Lowercase allergens from 'contains'/'may contain' lines or ingredients: milk, egg, peanut, tree nuts, soy, wheat, gluten, fish, shellfish, sesame")


@app.post("/api/label")
def read_label(file: UploadFile = File(...)):
    img = open_image(file.file.read())
    try:
        out = ask(vision_llm(), LabelInfo,
                  "You read packaged-food nutrition labels precisely. Report values "
                  "per serving as printed. Do not guess numbers that are not visible; "
                  "use 0 for them.",
                  "Read this nutrition label.", image_to_b64(img))
    except Exception as e:
        raise llm_error(e)
    return out.model_dump()


# --------------------------------------------------------------------------
# Step 4: instant feedback (deterministic rules: fast and predictable)
# --------------------------------------------------------------------------
class Amounts(BaseModel):
    calories: float = 0
    carbs_g: float = 0
    protein_g: float = 0
    fat_g: float = 0
    fiber_g: float = 0
    sugar_g: float = 0
    sodium_mg: Optional[float] = None
    allergens: List[str] = []


class FeedbackReq(BaseModel):
    item: Amounts       # what the user is about to eat (after portion slider)
    today: Amounts      # totals already logged today
    targets: dict
    conditions: List[str] = []
    allergies: List[str] = []
    goal: str = "maintain"


@app.post("/api/feedback")
def feedback(r: FeedbackReq):
    t, it, td = r.targets, r.item, r.today
    cond = {c.lower() for c in r.conditions}
    state = {"sev": 0}
    notes: List[str] = []

    def flag(level: int, text: str):
        state["sev"] = max(state["sev"], level)
        notes.append(text)

    found = [a for a in r.allergies
             if a and any(a in x.lower() or x.lower() in a for x in it.allergens if x)]
    if found:
        flag(2, f"Contains your allergen: {', '.join(found)}.")

    left_sugar = max(t.get("sugar_limit_g", 50) - td.sugar_g, 0)
    if it.sugar_g > left_sugar:
        flag(2 if "diabetes" in cond else 1,
             f"This has {it.sugar_g:.0f} g sugar. You have {left_sugar:.0f} g left in today's limit.")

    if it.sodium_mg is not None:
        left_na = max(t.get("sodium_limit_mg", 2000) - (td.sodium_mg or 0), 0)
        if it.sodium_mg > left_na:
            flag(2 if "hypertension" in cond else 1,
                 f"This has {it.sodium_mg:.0f} mg sodium; only {left_na:.0f} mg left today.")

    left_fat = max(t.get("fat_limit_g", 65) - td.fat_g, 0)
    if it.fat_g > left_fat:
        flag(2 if "cholesterol" in cond else 1,
             f"This has {it.fat_g:.0f} g fat; only {left_fat:.0f} g left today.")

    left_cal = t.get("calories", 2000) - td.calories
    if it.calories > left_cal:
        flag(1, f"{it.calories:.0f} kcal is more than the {max(left_cal, 0):.0f} kcal left in your day.")

    if state["sev"] == 2:
        verdict, headline = "avoid", "Not recommended for you."
    elif state["sev"] == 1:
        verdict, headline = "caution", "Okay occasionally, but watch your limits."
    else:
        verdict = "good"
        headline = ("Great choice, good source of fiber and fits your goal."
                    if it.fiber_g >= 3 else "Fits within your daily limits.")

    return {
        "verdict": verdict,
        "headline": headline,
        "notes": notes,
        "calories_left_after": round(left_cal - it.calories),
    }


# --------------------------------------------------------------------------
# Step 5: meal suggestions for the remaining calories
# --------------------------------------------------------------------------
class Idea(BaseModel):
    name: str
    approx_kcal: float
    why: str = Field(description="One short sentence")


class Ideas(BaseModel):
    ideas: List[Idea]


class SuggestReq(BaseModel):
    remaining_calories: float
    goal: str = "maintain"
    conditions: List[str] = []


@app.post("/api/suggest")
def suggest(r: SuggestReq):
    if r.remaining_calories < 40:
        return {"ideas": [], "message": "You've reached today's calorie target. Nothing more needed."}
    try:
        out = ask(text_llm(), Ideas,
                  "You are a dietitian. Suggest exactly 3 simple, healthy snack or "
                  "mini-meal ideas built around fruits and vegetables. Each must fit "
                  "within the calorie budget and respect the health conditions.",
                  f"Calories left today: {r.remaining_calories:.0f}\n"
                  f"Goal: {r.goal}\nConditions: {', '.join(r.conditions) or 'none'}")
    except Exception as e:
        raise llm_error(e)
    return out.model_dump()


# --------------------------------------------------------------------------
# Frontend
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")
