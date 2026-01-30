from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
import google.generativeai as genai
import json


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Define Models
class UserPreferences(BaseModel):
    likes: str
    dislikes: str
    budget: int
    personality: Optional[str] = ""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    api_key: str


class Gift(BaseModel):
    name: str
    match_confidence: int
    risk_level: str
    why_it_works: str
    personalization_tip: str


class GiftRecommendationResponse(BaseModel):
    gifts: List[Gift]
    session_id: str


class UserGiftIdea(BaseModel):
    gift_idea: str
    session_id: str
    user_preferences: UserPreferences
    api_key: str


class GiftEvaluation(BaseModel):
    rating: int
    explanation: str
    improved_version: str
    enters_top_4: bool


class RegenerateRequest(BaseModel):
    session_id: str
    user_preferences: UserPreferences


# Helper function to interact with Gemini
async def get_gift_recommendations(preferences: UserPreferences, api_key: str) -> List[Gift]:
    """Generate TOP 4 gift recommendations using Gemini 3 Flash"""

    genai.configure(api_key=api_key)

    system_instruction = """You are a Valentine's Day gift expert with deep emotional intelligence.
Your role is to recommend exactly 4 gifts that are thoughtful, personalized, and emotionally resonant.

CRITICAL RULES:
1. Always suggest EXACTLY 4 gifts
2. Always include 1 SAFE universal gift and 1 BOLD emotionally impactful gift
3. Match confidence must be realistic (60-95%)
4. Risk levels: "Safe", "Bold", or "High-Risk"
5. Remove any gift matching dislikes
6. Focus on emotional impact and personalization potential

Return ONLY valid JSON in this exact format:
{
  "gifts": [
    {
      "name": "Gift name",
      "match_confidence": 85,
      "risk_level": "Safe",
      "why_it_works": "Explanation based on what user told about her",
      "personalization_tip": "Quick actionable tip"
    }
  ]
}"""

    model = genai.GenerativeModel(
        model_name="gemini-3-flash-preview",
        system_instruction=system_instruction
    )

    prompt = f"""Based on this information about her:
Likes: {preferences.likes}
Dislikes: {preferences.dislikes}
Budget: ₹{preferences.budget}
{f"Personality/Context: {preferences.personality}" if preferences.personality else ""}

Generate exactly 4 Valentine's Day gift recommendations. Ensure one is SAFE and one is BOLD.
Return ONLY the JSON response, no additional text."""

    response = await model.generate_content_async(prompt)
    response_text = response.text

    # Parse the response
    try:
        # Clean the response - remove markdown code blocks if present
        clean_response = response_text.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.startswith("```"):
            clean_response = clean_response[3:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        clean_response = clean_response.strip()

        data = json.loads(clean_response)
        gifts = [Gift(**gift) for gift in data['gifts']]
        return gifts[:4]  # Ensure exactly 4
    except Exception as e:
        logging.error(f"Error parsing AI response: {e}, Response: {response_text}")
        # Fallback gifts
        return [
            Gift(
                name="Handwritten Love Letter with Pressed Flowers",
                match_confidence=85,
                risk_level="Safe",
                why_it_works="Personal and timeless, shows genuine effort and emotion",
                personalization_tip="Include specific memories from your relationship"
            ),
            Gift(
                name="Custom Star Map of Special Date",
                match_confidence=78,
                risk_level="Safe",
                why_it_works="Combines romance with personalization of meaningful moments",
                personalization_tip="Choose the date you first met or said 'I love you'"
            ),
            Gift(
                name="Weekend Getaway to Cozy Cabin",
                match_confidence=72,
                risk_level="Bold",
                why_it_works="Creates new memories and quality time together",
                personalization_tip="Pick a location she's mentioned wanting to visit"
            ),
            Gift(
                name="Jewelry with Hidden Message Engraving",
                match_confidence=80,
                risk_level="Safe",
                why_it_works="Classic romantic gesture with personal touch",
                personalization_tip="Engrave coordinates of where you met or a private phrase"
            )
        ]


async def evaluate_gift_idea(idea: str, preferences: UserPreferences, api_key: str) -> GiftEvaluation:
    """Evaluate user's gift idea and suggest improvements"""

    genai.configure(api_key=api_key)

    system_instruction = """You are a Valentine's Day gift critic with honest, constructive feedback.
Rate user gift ideas on a scale of 0-10 and suggest improvements.

Return ONLY valid JSON in this exact format:
{
  "rating": 7,
  "explanation": "Why this rating and what works/doesn't work",
  "improved_version": "Enhanced version of their idea",
  "enters_top_4": true
}"""

    model = genai.GenerativeModel(
        model_name="gemini-3-flash-preview",
        system_instruction=system_instruction
    )

    prompt = f"""User wants to gift: "{idea}"

Context about her:
Likes: {preferences.likes}
Dislikes: {preferences.dislikes}
Budget: ₹{preferences.budget}

Rate this idea (0-10), explain why, suggest an improved version, and determine if it's good enough to enter TOP 4 (rating >= 7).
Return ONLY the JSON response."""

    response = await model.generate_content_async(prompt)
    response_text = response.text

    try:
        clean_response = response_text.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        if clean_response.startswith("```"):
            clean_response = clean_response[3:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        clean_response = clean_response.strip()

        data = json.loads(clean_response)
        return GiftEvaluation(**data)
    except Exception as e:
        logging.error(f"Error parsing evaluation response: {e}")
        return GiftEvaluation(
            rating=6,
            explanation="Your idea shows thoughtfulness. Consider adding more personalization.",
            improved_version=f"{idea} with a personalized touch specific to her interests",
            enters_top_4=False
        )


# API Routes
@api_router.get("/")
async def root():
    return {"message": "Valentine Gift Finder API"}


@api_router.post("/gifts/generate", response_model=GiftRecommendationResponse)
async def generate_gifts(preferences: UserPreferences):
    """Generate TOP 4 gift recommendations"""
    try:
        # Validate API key is provided
        if not preferences.api_key or not preferences.api_key.strip():
            raise HTTPException(status_code=400, detail="API key is required")

        gifts = await get_gift_recommendations(preferences, preferences.api_key)

        # Store in database
        doc = {
            "session_id": preferences.session_id,
            "preferences": preferences.model_dump(exclude={"api_key"}),  # Don't store API key
            "gifts": [gift.model_dump() for gift in gifts],
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        await db.gift_sessions.insert_one(doc)

        return GiftRecommendationResponse(
            gifts=gifts,
            session_id=preferences.session_id
        )
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Error generating gifts: {error_msg}")

        # Check for quota exhaustion
        if "quota" in error_msg.lower() or "429" in error_msg or "resource_exhausted" in error_msg.lower():
            raise HTTPException(status_code=429, detail="API quota exhausted. Please update your API key.")

        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/gifts/evaluate", response_model=GiftEvaluation)
async def evaluate_user_gift(idea: UserGiftIdea):
    """Evaluate user's own gift idea"""
    try:
        # Validate API key is provided
        if not idea.api_key or not idea.api_key.strip():
            raise HTTPException(status_code=400, detail="API key is required")

        evaluation = await evaluate_gift_idea(idea.gift_idea, idea.user_preferences, idea.api_key)

        # Store evaluation
        doc = {
            "session_id": idea.session_id,
            "gift_idea": idea.gift_idea,
            "evaluation": evaluation.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        await db.gift_evaluations.insert_one(doc)

        return evaluation
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Error evaluating gift: {error_msg}")

        # Check for quota exhaustion
        if "quota" in error_msg.lower() or "429" in error_msg or "resource_exhausted" in error_msg.lower():
            raise HTTPException(status_code=429, detail="API quota exhausted. Please update your API key.")

        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/gifts/regenerate", response_model=GiftRecommendationResponse)
async def regenerate_gifts(request: RegenerateRequest):
    """Regenerate gift recommendations"""
    try:
        # Validate API key is provided
        if not request.user_preferences.api_key or not request.user_preferences.api_key.strip():
            raise HTTPException(status_code=400, detail="API key is required")

        # Create new session ID for regeneration
        new_preferences = request.user_preferences.model_copy()
        new_preferences.session_id = f"{request.session_id}_regen_{uuid.uuid4()}"

        gifts = await get_gift_recommendations(new_preferences, new_preferences.api_key)

        # Store in database
        doc = {
            "session_id": new_preferences.session_id,
            "original_session": request.session_id,
            "preferences": new_preferences.model_dump(exclude={"api_key"}),  # Don't store API key
            "gifts": [gift.model_dump() for gift in gifts],
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        await db.gift_sessions.insert_one(doc)

        return GiftRecommendationResponse(
            gifts=gifts,
            session_id=new_preferences.session_id
        )
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Error regenerating gifts: {error_msg}")

        # Check for quota exhaustion
        if "quota" in error_msg.lower() or "429" in error_msg or "resource_exhausted" in error_msg.lower():
            raise HTTPException(status_code=429, detail="API quota exhausted. Please update your API key.")

        raise HTTPException(status_code=500, detail=str(e))


# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
