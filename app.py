"""
FastAPI Web Application for AI SEO Analysis Tool
"""

import asyncio
import sys
import os
from fastapi import FastAPI, HTTPException, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, HttpUrl
from typing import List, Optional, Dict, Any
import uvicorn
import json

# Add the current directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ai_seo_engine import AISEOAnalyzer, AISearchScore

app = FastAPI(
    title="AI SEO Ranking Tool",
    description="Comprehensive analysis tool for ranking websites and content in AI search engines",
    version="1.0.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend if exists
if os.path.exists("static"):
    app.mount("/assets", StaticFiles(directory="static/assets"), name="assets")

# Lazy initialization of the AI SEO analyzer
analyzer = None

def get_analyzer():
    global analyzer
    if analyzer is None:
        analyzer = AISEOAnalyzer()
    return analyzer

# Templates (optional)
templates = None
if os.path.exists("templates"):
    templates = Jinja2Templates(directory="templates")

# Request/Response models
class AnalysisRequest(BaseModel):
    url: HttpUrl
    target_keywords: Optional[List[str]] = []

class AnalysisResponse(BaseModel):
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class CompetitiveAnalysisRequest(BaseModel):
    urls: List[HttpUrl]
    target_keywords: Optional[List[str]] = []


@app.get("/health")
async def health():
    """Health check for deployment platforms."""
    return {"status": "ok"}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve React frontend or fallback to template."""
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    if templates:
        return templates.TemplateResponse("index.html", {"request": request})
    return HTMLResponse("<h1>AI SEO Analyzer</h1><p>Frontend not found</p>")


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_url(request: AnalysisRequest):
    """
    Analyze a single URL for AI SEO ranking factors.
    """
    try:
        # Convert HttpUrl to string
        url = str(request.url)
        
        # Perform analysis
        result = await get_analyzer().analyze_url(url, request.target_keywords)
        
        if not result:
            return AnalysisResponse(
                success=False,
                error="Failed to analyze the URL. Please check if the URL is accessible."
            )
        
        # Convert dataclass to dict for JSON serialization
        result_dict = {
            'url': url,
            'total_score': result.total_score,
            'authority_trust_score': result.authority_trust_score,
            'content_quality_score': result.content_quality_score,
            'user_experience_score': result.user_experience_score,
            'chatgpt_score': result.chatgpt_score,
            'perplexity_score': result.perplexity_score,
            'gemini_score': result.gemini_score,
            'detailed_scores': {
                'off_page_authority': result.off_page_authority,
                'source_credibility': result.source_credibility,
                'website_authoritativeness': result.website_authoritativeness,
                'semantic_relevance': result.semantic_relevance,
                'content_depth': result.content_depth,
                'content_freshness': result.content_freshness,
                'research_backed': result.research_backed,
                'structured_formatting': result.structured_formatting,
                'conversational_tone': result.conversational_tone,
                'technical_seo': result.technical_seo,
                'multimedia_inclusion': result.multimedia_inclusion
            },
            'recommendations': result.recommendations,
            'strengths': result.strengths,
            'weaknesses': result.weaknesses,
            'grade': get_letter_grade(result.total_score),
            'ai_engine_rankings': {
                'chatgpt': {
                    'score': result.chatgpt_score,
                    'grade': get_letter_grade(result.chatgpt_score),
                    'ranking': get_ranking_position(result.chatgpt_score)
                },
                'perplexity': {
                    'score': result.perplexity_score,
                    'grade': get_letter_grade(result.perplexity_score),
                    'ranking': get_ranking_position(result.perplexity_score)
                },
                'gemini': {
                    'score': result.gemini_score,
                    'grade': get_letter_grade(result.gemini_score),
                    'ranking': get_ranking_position(result.gemini_score)
                }
            }
        }
        
        return AnalysisResponse(success=True, data=result_dict)
        
    except Exception as e:
        print(f"Error analyzing URL: {str(e)}")
        return AnalysisResponse(
            success=False,
            error=f"Analysis failed: {str(e)}"
        )


@app.post("/api/analyze-competitive", response_model=AnalysisResponse)
async def analyze_competitive(request: CompetitiveAnalysisRequest):
    """
    Analyze multiple URLs for competitive comparison.
    """
    try:
        # Convert HttpUrl objects to strings
        urls = [str(url) for url in request.urls]
        
        # Perform competitive analysis
        results = await analyzer.analyze_multiple_urls(urls, request.target_keywords)
        insights = analyzer.get_competitive_insights(results)
        
        # Convert results to serializable format
        competitive_data = {
            'individual_results': {},
            'competitive_insights': insights
        }
        
        for url, result in results.items():
            competitive_data['individual_results'][url] = {
                'total_score': result.total_score,
                'authority_trust_score': result.authority_trust_score,
                'content_quality_score': result.content_quality_score,
                'user_experience_score': result.user_experience_score,
                'chatgpt_score': result.chatgpt_score,
                'perplexity_score': result.perplexity_score,
                'gemini_score': result.gemini_score,
                'grade': get_letter_grade(result.total_score),
                'strengths': result.strengths[:3],  # Top 3 strengths
                'weaknesses': result.weaknesses[:3]  # Top 3 weaknesses
            }
        
        return AnalysisResponse(success=True, data=competitive_data)
        
    except Exception as e:
        print(f"Error in competitive analysis: {str(e)}")
        return AnalysisResponse(
            success=False,
            error=f"Competitive analysis failed: {str(e)}"
        )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "AI SEO Analysis Tool is running"}


# Helper functions
def get_letter_grade(score: float) -> str:
    """Convert numerical score to letter grade."""
    if score >= 9.0:
        return "A+"
    elif score >= 8.5:
        return "A"
    elif score >= 8.0:
        return "A-"
    elif score >= 7.5:
        return "B+"
    elif score >= 7.0:
        return "B"
    elif score >= 6.5:
        return "B-"
    elif score >= 6.0:
        return "C+"
    elif score >= 5.5:
        return "C"
    elif score >= 5.0:
        return "C-"
    elif score >= 4.0:
        return "D"
    else:
        return "F"


def get_ranking_position(score: float) -> str:
    """Estimate ranking position based on score."""
    if score >= 9.0:
        return "Top 3"
    elif score >= 8.0:
        return "Top 10"
    elif score >= 7.0:
        return "Top 20"
    elif score >= 6.0:
        return "Top 50"
    elif score >= 5.0:
        return "Top 100"
    else:
        return "Beyond 100"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
