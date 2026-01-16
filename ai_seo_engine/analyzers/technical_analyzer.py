"""
Technical Analyzer - Handles technical SEO, structured formatting, and multimedia analysis.
"""

import asyncio
import aiohttp
import requests
import re
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse
import json
import time


class TechnicalAnalyzer:
    """Analyzes technical SEO factors, page structure, and multimedia content."""
    
    def __init__(self):
        """Initialize the technical analyzer."""
        self.session = None
    
    async def get_session(self):
        """Get or create aiohttp session."""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session
    
    async def analyze_structured_formatting(self, page_data: Dict) -> float:
        """
        Analyze structured formatting and readability.
        
        Based on scoring algorithm:
        - Readability Score (RS): Flesch-Kincaid Reading Ease
        - Formatting Score (FS): Use of headings, lists, bold text
        - Schema Markup Score (SMS): Presence and validity of schema
        """
        
        content = page_data.get('text', '')
        html = page_data.get('html', '')
        headings = page_data.get('headings', [])
        
        if not content:
            return 0.0
        
        # Calculate readability score
        readability_score = self._calculate_readability_score(content)
        
        # Calculate formatting score
        formatting_score = self._calculate_formatting_score(html, headings)
        
        # Calculate schema markup score
        schema_score = self._calculate_schema_score(html)
        
        # Weighted combination: Readability(40%) + Formatting(40%) + Schema(20%)
        structured_score = (
            readability_score * 0.40 +
            formatting_score * 0.40 +
            schema_score * 0.20
        )
        
        return min(structured_score, 10.0)
    
    async def analyze_technical_seo(self, url: str) -> float:
        """
        Analyze technical SEO compatibility.
        
        Based on scoring algorithm:
        - Page Speed Score (PSS): Google PageSpeed Insights score
        - Mobile-Friendliness Score (MFS): Mobile optimization
        """
        
        # Page speed analysis
        speed_score = await self._analyze_page_speed(url)
        
        # Mobile-friendliness analysis
        mobile_score = await self._analyze_mobile_friendliness(url)
        
        # Additional technical factors
        https_score = self._check_https(url)
        url_structure_score = self._analyze_url_structure(url)
        
        # Weighted combination: Speed(40%) + Mobile(30%) + HTTPS(15%) + URL(15%)
        technical_score = (
            speed_score * 0.40 +
            mobile_score * 0.30 +
            https_score * 0.15 +
            url_structure_score * 0.15
        )
        
        return min(technical_score, 10.0)
    
    async def analyze_multimedia_inclusion(self, page_data: Dict) -> float:
        """
        Analyze multimedia inclusion.
        
        Based on scoring algorithm:
        - Multimedia Score (MS): Count and quality of images, videos
        """
        
        html = page_data.get('html', '')
        
        if not html:
            return 0.0
        
        # Count multimedia elements
        image_score = self._analyze_images(html)
        video_score = self._analyze_videos(html)
        interactive_score = self._analyze_interactive_elements(html)
        
        # Weighted combination: Images(50%) + Videos(30%) + Interactive(20%)
        multimedia_score = (
            image_score * 0.50 +
            video_score * 0.30 +
            interactive_score * 0.20
        )
        
        return min(multimedia_score, 10.0)
    
    # Helper methods for structured formatting
    
    def _calculate_readability_score(self, content: str) -> float:
        """Calculate readability score using Flesch-Kincaid."""
        
        try:
            import textstat
            flesch_score = textstat.flesch_reading_ease(content)
            
            # Convert Flesch score to 0-10 scale
            # 90-100: Very Easy (10 points)
            # 80-90: Easy (8 points)
            # 70-80: Fairly Easy (7 points)
            # 60-70: Standard (6 points)
            # 50-60: Fairly Difficult (5 points)
            # 30-50: Difficult (3 points)
            # 0-30: Very Difficult (1 point)
            
            if flesch_score >= 90:
                return 10.0
            elif flesch_score >= 80:
                return 8.0
            elif flesch_score >= 70:
                return 7.0
            elif flesch_score >= 60:
                return 6.0
            elif flesch_score >= 50:
                return 5.0
            elif flesch_score >= 30:
                return 3.0
            else:
                return 1.0
                
        except (ImportError, Exception):
            # Fallback calculation if textstat not available
            return self._simple_readability_score(content)
    
    def _simple_readability_score(self, content: str) -> float:
        """Simple readability calculation without external library."""
        
        sentences = len(re.split(r'[.!?]', content))
        words = len(content.split())
        
        if sentences == 0 or words == 0:
            return 0.0
        
        avg_sentence_length = words / sentences
        
        # Optimal: 15-20 words per sentence
        if 15 <= avg_sentence_length <= 20:
            return 8.0
        elif 12 <= avg_sentence_length < 15 or 20 < avg_sentence_length <= 25:
            return 6.0
        elif 10 <= avg_sentence_length < 12 or 25 < avg_sentence_length <= 30:
            return 4.0
        else:
            return 2.0
    
    def _calculate_formatting_score(self, html: str, headings: List[str]) -> float:
        """Calculate formatting quality score."""
        
        if not html:
            return 0.0
        
        score = 0
        
        # Check heading structure (30% of formatting score)
        h1_count = html.count('<h1')
        h2_count = html.count('<h2')
        h3_count = html.count('<h3')
        
        if h1_count == 1:  # Exactly one H1
            score += 3
        
        if h2_count >= 3:  # Multiple H2s
            score += 3
        elif h2_count >= 1:
            score += 1.5
        
        if h3_count > 0:  # Some H3s
            score += 1
        
        # Check lists (25% of formatting score)
        ul_count = html.count('<ul')
        ol_count = html.count('<ol')
        
        if ul_count + ol_count >= 3:
            score += 2.5
        elif ul_count + ol_count >= 1:
            score += 1.5
        
        # Check text formatting (25% of formatting score)
        bold_count = html.count('<strong') + html.count('<b>')
        italic_count = html.count('<em') + html.count('<i>')
        
        if bold_count >= 5:
            score += 1.5
        elif bold_count >= 2:
            score += 1
        
        if italic_count >= 2:
            score += 1
        elif italic_count >= 1:
            score += 0.5
        
        # Check paragraph structure (20% of formatting score)
        paragraph_count = html.count('<p')
        
        if paragraph_count >= 10:
            score += 2
        elif paragraph_count >= 5:
            score += 1.5
        elif paragraph_count >= 2:
            score += 1
        
        return min(score, 10.0)
    
    def _calculate_schema_score(self, html: str) -> float:
        """Calculate schema markup score."""
        
        if not html:
            return 0.0
        
        schema_indicators = [
            'application/ld+json',
            'itemscope',
            'itemtype',
            'itemprop',
            'schema.org'
        ]
        
        schema_count = sum(1 for indicator in schema_indicators if indicator in html)
        
        # Presence of multiple schema types = higher score
        if schema_count >= 3:
            return 10.0
        elif schema_count >= 2:
            return 7.0
        elif schema_count >= 1:
            return 5.0
        else:
            return 0.0
    
    # Helper methods for technical SEO
    
    async def _analyze_page_speed(self, url: str) -> float:
        """Analyze page speed using various metrics."""
        
        try:
            # Simple response time measurement
            start_time = time.time()
            
            session = await self.get_session()
            async with session.get(url, timeout=30) as response:
                await response.text()
                response_time = time.time() - start_time
            
            # Convert response time to score
            # < 1s = 10 points
            # 1-2s = 8 points
            # 2-3s = 6 points
            # 3-4s = 4 points
            # > 4s = 2 points
            
            if response_time < 1.0:
                return 10.0
            elif response_time < 2.0:
                return 8.0
            elif response_time < 3.0:
                return 6.0
            elif response_time < 4.0:
                return 4.0
            else:
                return 2.0
                
        except Exception as e:
            print(f"Error analyzing page speed for {url}: {str(e)}")
            return 5.0  # Neutral score on error
    
    async def _analyze_mobile_friendliness(self, url: str) -> float:
        """Analyze mobile-friendliness."""
        
        try:
            session = await self.get_session()
            async with session.get(url) as response:
                html = await response.text()
            
            # Check for mobile-friendly indicators
            mobile_indicators = [
                'viewport',
                'responsive',
                'mobile-friendly',
                '@media',
                'max-width',
                'min-width'
            ]
            
            mobile_score = sum(1 for indicator in mobile_indicators if indicator in html.lower())
            
            # Additional checks
            if 'width=device-width' in html:
                mobile_score += 2
            
            if 'initial-scale=1' in html:
                mobile_score += 1
            
            return min(mobile_score / 3 * 10, 10.0)
            
        except Exception as e:
            print(f"Error analyzing mobile-friendliness for {url}: {str(e)}")
            return 5.0
    
    def _check_https(self, url: str) -> float:
        """Check if URL uses HTTPS."""
        return 10.0 if url.startswith('https://') else 0.0
    
    def _analyze_url_structure(self, url: str) -> float:
        """Analyze URL structure quality."""
        
        parsed = urlparse(url)
        path = parsed.path
        
        score = 0
        
        # Check URL length (shorter is better)
        if len(url) < 50:
            score += 3
        elif len(url) < 100:
            score += 2
        elif len(url) < 150:
            score += 1
        
        # Check for hyphens (good for readability)
        if '-' in path:
            score += 2
        
        # Check for descriptive path
        if len(path.split('/')) >= 2:
            score += 2
        
        # Penalize for query parameters in main content URLs
        if '?' in url and len(parsed.query) > 20:
            score -= 1
        
        # Penalize for underscores (hyphens preferred)
        if '_' in path:
            score -= 1
        
        return max(min(score, 10.0), 0.0)
    
    # Helper methods for multimedia analysis
    
    def _analyze_images(self, html: str) -> float:
        """Analyze image usage and optimization."""
        
        if not html:
            return 0.0
        
        # Count images
        img_tags = re.findall(r'<img[^>]*>', html, re.IGNORECASE)
        img_count = len(img_tags)
        
        if img_count == 0:
            return 0.0
        
        score = 0
        
        # Base score for having images
        if img_count >= 5:
            score += 5
        elif img_count >= 3:
            score += 4
        elif img_count >= 1:
            score += 3
        
        # Check for alt text
        alt_count = sum(1 for img in img_tags if 'alt=' in img)
        alt_ratio = alt_count / img_count if img_count > 0 else 0
        score += alt_ratio * 3
        
        # Check for responsive images
        responsive_count = sum(1 for img in img_tags if 'srcset' in img or 'sizes' in img)
        responsive_ratio = responsive_count / img_count if img_count > 0 else 0
        score += responsive_ratio * 2
        
        return min(score, 10.0)
    
    def _analyze_videos(self, html: str) -> float:
        """Analyze video content."""
        
        if not html:
            return 0.0
        
        # Count video elements
        video_count = html.count('<video')
        iframe_count = len(re.findall(r'<iframe[^>]*(?:youtube|vimeo|dailymotion)[^>]*>', html, re.IGNORECASE))
        
        total_videos = video_count + iframe_count
        
        if total_videos == 0:
            return 5.0  # Neutral - not all content needs video
        
        # Score based on video presence and optimization
        score = 0
        
        if total_videos >= 3:
            score += 8
        elif total_videos >= 2:
            score += 6
        elif total_videos >= 1:
            score += 4
        
        # Check for video optimization indicators
        if 'poster=' in html:  # Video thumbnail
            score += 1
        
        if 'controls' in html:  # Video controls
            score += 1
        
        return min(score, 10.0)
    
    def _analyze_interactive_elements(self, html: str) -> float:
        """Analyze interactive elements."""
        
        if not html:
            return 0.0
        
        interactive_elements = [
            '<button',
            '<form',
            'onclick=',
            'onchange=',
            'data-toggle',
            'data-target',
            'accordion',
            'carousel',
            'modal',
            'dropdown'
        ]
        
        interactive_count = sum(1 for element in interactive_elements if element in html.lower())
        
        # Score based on interactivity
        if interactive_count >= 5:
            return 10.0
        elif interactive_count >= 3:
            return 7.0
        elif interactive_count >= 1:
            return 5.0
        else:
            return 3.0  # Some interactivity expected for modern sites
    
    async def close_session(self):
        """Close the aiohttp session."""
        if self.session:
            await self.session.close()
            self.session = None
    
    def __del__(self):
        """Cleanup on destruction."""
        if self.session and not self.session.closed:
            # Schedule cleanup, but don't block
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self.close_session())
            except:
                pass
