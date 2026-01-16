"""
AI SEO Analyzer - Core analysis engine for ranking websites and content for AI search engines.
This module implements the comprehensive scoring algorithms based on AI SEO ranking factors.
"""

import asyncio
import aiohttp
import requests
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
import math
import re
import json
from datetime import datetime, timedelta
import time

from ..analyzers.content_analyzer import ContentAnalyzer
from ..analyzers.technical_analyzer import TechnicalAnalyzer
from ..analyzers.authority_analyzer import AuthorityAnalyzer
from ..utils.web_scraper import WebScraper
from ..utils.nlp_processor import NLPProcessor


@dataclass
class AISearchEngineWeights:
    """Weights for different AI search engines based on their ranking preferences."""
    
    # ChatGPT weights (heavily focused on brand authority and educational content)
    chatgpt: Dict[str, float] = field(default_factory=lambda: {
        'authority_trust': 0.45,  # Higher weight on authority
        'content_quality': 0.35,
        'user_experience': 0.20
    })
    
    # Perplexity weights (balanced approach with emphasis on freshness and structure)
    perplexity: Dict[str, float] = field(default_factory=lambda: {
        'authority_trust': 0.35,
        'content_quality': 0.40,  # Higher weight on content quality
        'user_experience': 0.25
    })
    
    # Gemini weights (Google-influenced, technical SEO important)
    gemini: Dict[str, float] = field(default_factory=lambda: {
        'authority_trust': 0.30,
        'content_quality': 0.35,
        'user_experience': 0.35  # Higher weight on technical factors
    })


@dataclass
class AISearchScore:
    """Comprehensive AI SEO score for a piece of content."""
    
    # Overall scores
    total_score: float = 0.0
    authority_trust_score: float = 0.0
    content_quality_score: float = 0.0
    user_experience_score: float = 0.0
    
    # Engine-specific scores
    chatgpt_score: float = 0.0
    perplexity_score: float = 0.0
    gemini_score: float = 0.0
    
    # Detailed component scores
    off_page_authority: float = 0.0
    source_credibility: float = 0.0
    website_authoritativeness: float = 0.0
    semantic_relevance: float = 0.0
    content_depth: float = 0.0
    content_freshness: float = 0.0
    research_backed: float = 0.0
    structured_formatting: float = 0.0
    conversational_tone: float = 0.0
    technical_seo: float = 0.0
    multimedia_inclusion: float = 0.0
    
    # Recommendations and insights
    recommendations: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)


class AISEOAnalyzer:
    """Main AI SEO analysis engine that orchestrates all analysis components."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the AI SEO analyzer with configuration."""
        self.config = config or {}
        self.weights = AISearchEngineWeights()
        
        # Initialize component analyzers
        self.content_analyzer = ContentAnalyzer()
        self.technical_analyzer = TechnicalAnalyzer()
        self.authority_analyzer = AuthorityAnalyzer()
        self.web_scraper = WebScraper()
        self.nlp_processor = NLPProcessor()
        
        # API keys and configurations
        self.api_keys = self.config.get('api_keys', {})
    
    async def analyze_url(self, url: str, target_keywords: List[str] = None) -> AISearchScore:
        """
        Perform comprehensive AI SEO analysis on a given URL.
        
        Args:
            url: The URL to analyze
            target_keywords: Optional list of target keywords for intent analysis
            
        Returns:
            AISearchScore object with comprehensive scoring and recommendations
        """
        try:
            # Step 1: Scrape and extract content
            page_data = await self.web_scraper.scrape_page(url)
            if not page_data:
                raise ValueError(f"Failed to scrape content from {url}")
            
            # Step 2: Analyze different components in parallel
            tasks = [
                self._analyze_authority_trust(url, page_data),
                self._analyze_content_quality(page_data, target_keywords),
                self._analyze_user_experience(url, page_data)
            ]
            
            authority_score, content_score, ux_score = await asyncio.gather(*tasks)
            
            # Step 3: Calculate overall scores
            total_score = self._calculate_total_score(authority_score, content_score, ux_score)
            
            # Step 4: Calculate engine-specific scores
            engine_scores = self._calculate_engine_scores(authority_score, content_score, ux_score)
            
            # Step 5: Generate recommendations
            recommendations = self._generate_recommendations(authority_score, content_score, ux_score)
            
            # Step 6: Compile final score object
            final_score = AISearchScore(
                total_score=total_score,
                authority_trust_score=authority_score.get('total', 0),
                content_quality_score=content_score.get('total', 0),
                user_experience_score=ux_score.get('total', 0),
                chatgpt_score=engine_scores['chatgpt'],
                perplexity_score=engine_scores['perplexity'],
                gemini_score=engine_scores['gemini'],
                **authority_score,
                **content_score,
                **ux_score,
                recommendations=recommendations['recommendations'],
                strengths=recommendations['strengths'],
                weaknesses=recommendations['weaknesses']
            )
            
            return final_score
            
        except Exception as e:
            print(f"Error analyzing URL {url}: {str(e)}")
            return AISearchScore()
    
    async def _analyze_authority_trust(self, url: str, page_data: Dict) -> Dict[str, float]:
        """Analyze authority and trust factors (35% of total score)."""
        
        # Off-page authority analysis (15% weight)
        off_page_score = await self.authority_analyzer.analyze_off_page_authority(url)
        
        # Source credibility analysis (10% weight)
        credibility_score = await self.authority_analyzer.analyze_source_credibility(page_data)
        
        # Website authoritativeness (10% weight)
        authoritativeness_score = await self.authority_analyzer.analyze_website_authoritativeness(url)
        
        # Calculate weighted total
        total_score = (
            off_page_score * 0.15 +
            credibility_score * 0.10 +
            authoritativeness_score * 0.10
        ) / 0.35 * 10  # Normalize to 10-point scale
        
        return {
            'total': min(total_score, 10.0),
            'off_page_authority': off_page_score,
            'source_credibility': credibility_score,
            'website_authoritativeness': authoritativeness_score
        }
    
    async def _analyze_content_quality(self, page_data: Dict, target_keywords: List[str]) -> Dict[str, float]:
        """Analyze content quality and relevance factors (40% of total score)."""
        
        # Semantic relevance analysis (15% weight)
        semantic_score = await self.content_analyzer.analyze_semantic_relevance(page_data, target_keywords)
        
        # Content depth analysis (10% weight)
        depth_score = await self.content_analyzer.analyze_content_depth(page_data)
        
        # Content freshness analysis (7.5% weight)
        freshness_score = await self.content_analyzer.analyze_content_freshness(page_data)
        
        # Research-backed content analysis (7.5% weight)
        research_score = await self.content_analyzer.analyze_research_backing(page_data)
        
        # Calculate weighted total
        total_score = (
            semantic_score * 0.15 +
            depth_score * 0.10 +
            freshness_score * 0.075 +
            research_score * 0.075
        ) / 0.40 * 10  # Normalize to 10-point scale
        
        return {
            'total': min(total_score, 10.0),
            'semantic_relevance': semantic_score,
            'content_depth': depth_score,
            'content_freshness': freshness_score,
            'research_backed': research_score
        }
    
    async def _analyze_user_experience(self, url: str, page_data: Dict) -> Dict[str, float]:
        """Analyze user experience and technical factors (25% of total score)."""
        
        # Structured formatting analysis (8% weight)
        formatting_score = await self.technical_analyzer.analyze_structured_formatting(page_data)
        
        # Conversational tone analysis (5% weight)
        tone_score = await self.content_analyzer.analyze_conversational_tone(page_data)
        
        # Technical SEO analysis (8% weight)
        technical_score = await self.technical_analyzer.analyze_technical_seo(url)
        
        # Multimedia inclusion analysis (4% weight)
        multimedia_score = await self.technical_analyzer.analyze_multimedia_inclusion(page_data)
        
        # Calculate weighted total
        total_score = (
            formatting_score * 0.08 +
            tone_score * 0.05 +
            technical_score * 0.08 +
            multimedia_score * 0.04
        ) / 0.25 * 10  # Normalize to 10-point scale
        
        return {
            'total': min(total_score, 10.0),
            'structured_formatting': formatting_score,
            'conversational_tone': tone_score,
            'technical_seo': technical_score,
            'multimedia_inclusion': multimedia_score
        }
    
    def _calculate_total_score(self, authority: Dict, content: Dict, ux: Dict) -> float:
        """Calculate the overall AI SEO score."""
        return (
            authority['total'] * 0.35 +
            content['total'] * 0.40 +
            ux['total'] * 0.25
        )
    
    def _calculate_engine_scores(self, authority: Dict, content: Dict, ux: Dict) -> Dict[str, float]:
        """Calculate scores for specific AI search engines."""
        
        chatgpt_score = (
            authority['total'] * self.weights.chatgpt['authority_trust'] +
            content['total'] * self.weights.chatgpt['content_quality'] +
            ux['total'] * self.weights.chatgpt['user_experience']
        )
        
        perplexity_score = (
            authority['total'] * self.weights.perplexity['authority_trust'] +
            content['total'] * self.weights.perplexity['content_quality'] +
            ux['total'] * self.weights.perplexity['user_experience']
        )
        
        gemini_score = (
            authority['total'] * self.weights.gemini['authority_trust'] +
            content['total'] * self.weights.gemini['content_quality'] +
            ux['total'] * self.weights.gemini['user_experience']
        )
        
        return {
            'chatgpt': min(chatgpt_score, 10.0),
            'perplexity': min(perplexity_score, 10.0),
            'gemini': min(gemini_score, 10.0)
        }
    
    def _generate_recommendations(self, authority: Dict, content: Dict, ux: Dict) -> Dict[str, List[str]]:
        """Generate actionable recommendations based on analysis results."""
        
        recommendations = []
        strengths = []
        weaknesses = []
        
        # Authority recommendations
        if authority['off_page_authority'] < 5:
            recommendations.append("Focus on building high-quality backlinks from authoritative domains")
            recommendations.append("Increase brand mentions across reputable websites and platforms")
            weaknesses.append("Low off-page authority")
        else:
            strengths.append("Strong off-page authority")
        
        if authority['source_credibility'] < 5:
            recommendations.append("Add more citations from authoritative sources (.edu, .gov, industry leaders)")
            recommendations.append("Include author bios with credentials and expertise indicators")
            weaknesses.append("Insufficient source credibility")
        else:
            strengths.append("Good source credibility")
        
        # Content recommendations
        if content['semantic_relevance'] < 5:
            recommendations.append("Improve topic coverage by addressing related subtopics comprehensively")
            recommendations.append("Add more LSI keywords naturally throughout the content")
            recommendations.append("Create Q&A sections to address user queries directly")
            weaknesses.append("Poor semantic relevance")
        else:
            strengths.append("Good semantic relevance")
        
        if content['content_depth'] < 5:
            recommendations.append("Expand content to provide more comprehensive coverage (aim for 2000+ words)")
            recommendations.append("Create pillar pages with supporting cluster content")
            weaknesses.append("Insufficient content depth")
        else:
            strengths.append("Comprehensive content depth")
        
        if content['content_freshness'] < 5:
            recommendations.append("Update content regularly with fresh data and insights")
            recommendations.append("Add recent statistics and current examples")
            weaknesses.append("Outdated content")
        else:
            strengths.append("Fresh, up-to-date content")
        
        # UX recommendations
        if ux['structured_formatting'] < 5:
            recommendations.append("Improve content structure with clear headings (H1, H2, H3)")
            recommendations.append("Add bullet points, numbered lists, and summary boxes")
            recommendations.append("Implement schema markup for better AI understanding")
            weaknesses.append("Poor content structure")
        else:
            strengths.append("Well-structured content")
        
        if ux['conversational_tone'] < 5:
            recommendations.append("Write in a more conversational tone with contractions and active voice")
            recommendations.append("Add FAQ sections that mirror natural user questions")
            weaknesses.append("Formal, non-conversational tone")
        else:
            strengths.append("Natural, conversational tone")
        
        if ux['technical_seo'] < 5:
            recommendations.append("Improve page loading speed and mobile optimization")
            recommendations.append("Fix technical SEO issues (broken links, crawl errors)")
            weaknesses.append("Technical SEO issues")
        else:
            strengths.append("Strong technical SEO foundation")
        
        if ux['multimedia_inclusion'] < 5:
            recommendations.append("Add relevant images, videos, and interactive content")
            recommendations.append("Optimize multimedia with proper alt text and descriptions")
            weaknesses.append("Lacks multimedia content")
        else:
            strengths.append("Good use of multimedia")
        
        return {
            'recommendations': recommendations,
            'strengths': strengths,
            'weaknesses': weaknesses
        }
    
    async def analyze_multiple_urls(self, urls: List[str], target_keywords: List[str] = None) -> Dict[str, AISearchScore]:
        """Analyze multiple URLs concurrently for competitive analysis."""
        
        tasks = [self.analyze_url(url, target_keywords) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return {
            url: result if not isinstance(result, Exception) else AISearchScore()
            for url, result in zip(urls, results)
        }
    
    def get_competitive_insights(self, results: Dict[str, AISearchScore]) -> Dict[str, Any]:
        """Generate competitive insights from multiple URL analysis."""
        
        if not results:
            return {}
        
        scores = {url: score.total_score for url, score in results.items()}
        sorted_urls = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        best_performer = sorted_urls[0] if sorted_urls else None
        worst_performer = sorted_urls[-1] if sorted_urls else None
        
        avg_score = sum(scores.values()) / len(scores) if scores else 0
        
        return {
            'ranking': sorted_urls,
            'best_performer': best_performer,
            'worst_performer': worst_performer,
            'average_score': avg_score,
            'score_distribution': {
                'excellent': len([s for s in scores.values() if s >= 8.0]),
                'good': len([s for s in scores.values() if 6.0 <= s < 8.0]),
                'fair': len([s for s in scores.values() if 4.0 <= s < 6.0]),
                'poor': len([s for s in scores.values() if s < 4.0])
            }
        }
