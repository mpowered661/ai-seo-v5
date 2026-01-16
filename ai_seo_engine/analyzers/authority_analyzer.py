"""
Authority Analyzer - Handles authority, trust, and credibility analysis.
"""

import asyncio
import aiohttp
import requests
import re
import math
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse, quote_plus
import json


class AuthorityAnalyzer:
    """Analyzes authority, trust, and credibility factors for AI SEO."""
    
    def __init__(self, api_keys: Optional[Dict] = None):
        """Initialize the authority analyzer."""
        self.api_keys = api_keys or {}
        self.session = None
    
    async def get_session(self):
        """Get or create aiohttp session."""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session
    
    async def analyze_off_page_authority(self, url: str) -> float:
        """
        Analyze off-page authority factors.
        
        Based on scoring algorithm:
        - Backlink Quality Score (BQS): (Σ(DA of linking domain) / Number of backlinks) / 10
        - Brand Mention Score (BMS): log10(Number of brand mentions + 1) * 2
        - Domain Authority Score (DAS): DA / 10
        """
        
        # Get domain from URL
        domain = urlparse(url).netloc
        
        # Analyze backlinks
        backlink_score = await self._analyze_backlinks(domain)
        
        # Analyze brand mentions
        brand_mention_score = await self._analyze_brand_mentions(domain)
        
        # Analyze domain authority
        domain_authority_score = await self._analyze_domain_authority(domain)
        
        # Weighted combination: BQS(50%) + BMS(30%) + DAS(20%)
        off_page_score = (
            backlink_score * 0.50 +
            brand_mention_score * 0.30 +
            domain_authority_score * 0.20
        )
        
        return min(off_page_score, 10.0)
    
    async def analyze_source_credibility(self, page_data: Dict) -> float:
        """
        Analyze source credibility and citations.
        
        Based on scoring algorithm:
        - Citation Quality Score (CQS): (Σ(DA of cited domain) / Number of citations) / 10
        - Citation Freshness Score (CFS): 10 - (Average age of citations in years)
        - Author Expertise Score (AES): Qualitative score (0-10)
        """
        
        external_links = page_data.get('external_links', [])
        content = page_data.get('text', '')
        
        # Analyze citation quality
        citation_quality_score = await self._analyze_citation_quality(external_links)
        
        # Analyze citation freshness
        citation_freshness_score = await self._analyze_citation_freshness(external_links)
        
        # Analyze author expertise
        author_expertise_score = await self._analyze_author_expertise(page_data)
        
        # Weighted combination: CQS(50%) + CFS(30%) + AES(20%)
        credibility_score = (
            citation_quality_score * 0.50 +
            citation_freshness_score * 0.30 +
            author_expertise_score * 0.20
        )
        
        return min(credibility_score, 10.0)
    
    async def analyze_website_authoritativeness(self, url: str) -> float:
        """
        Analyze overall website authoritativeness.
        
        Based on scoring algorithm:
        - Topical Specialization Score (TSS): 0-10 based on niche focus
        - Awards & Recognition Score (ARS): 0-10 based on awards
        - Online Reputation Score (ORS): (Average star rating / 5) * 10
        """
        
        domain = urlparse(url).netloc
        
        # Analyze topical specialization
        specialization_score = await self._analyze_topical_specialization(url)
        
        # Analyze awards and recognition
        awards_score = await self._analyze_awards_recognition(url)
        
        # Analyze online reputation
        reputation_score = await self._analyze_online_reputation(domain)
        
        # Weighted combination: TSS(40%) + ARS(30%) + ORS(30%)
        authoritativeness_score = (
            specialization_score * 0.40 +
            awards_score * 0.30 +
            reputation_score * 0.30
        )
        
        return min(authoritativeness_score, 10.0)
    
    # Helper methods for off-page authority
    
    async def _analyze_backlinks(self, domain: str) -> float:
        """Analyze backlink quality and quantity."""
        
        # Try multiple approaches for backlink analysis
        score = 0.0
        
        # Method 1: Check with Moz API (if available)
        if 'moz_access_id' in self.api_keys and 'moz_secret_key' in self.api_keys:
            score = await self._get_moz_backlink_data(domain)
        
        # Method 2: Simple domain age/popularity estimation
        if score == 0.0:
            score = await self._estimate_domain_popularity(domain)
        
        return min(score, 10.0)
    
    async def _analyze_brand_mentions(self, domain: str) -> float:
        """Analyze brand mentions across the web."""
        
        brand_name = domain.replace('www.', '').split('.')[0]
        
        # Search for brand mentions (simplified approach)
        mention_count = await self._search_brand_mentions(brand_name)
        
        # BMS = log10(mentions + 1) * 2
        brand_mention_score = math.log10(mention_count + 1) * 2
        
        return min(brand_mention_score, 10.0)
    
    async def _analyze_domain_authority(self, domain: str) -> float:
        """Analyze domain authority."""
        
        # Try to get domain authority from various sources
        da_score = await self._get_domain_authority_estimate(domain)
        
        # DAS = DA / 10
        return min(da_score / 10, 10.0)
    
    async def _get_domain_authority_estimate(self, domain: str) -> float:
        """Estimate domain authority using various indicators."""
        
        score = 50.0  # Default neutral score
        
        # Check domain characteristics
        if domain.endswith('.edu'):
            score += 20
        elif domain.endswith('.gov'):
            score += 25
        elif domain.endswith('.org'):
            score += 10
        
        # Check for well-known domains
        high_authority_domains = [
            'wikipedia.org', 'google.com', 'microsoft.com', 'apple.com',
            'amazon.com', 'facebook.com', 'twitter.com', 'linkedin.com',
            'youtube.com', 'reddit.com', 'stackoverflow.com', 'github.com',
            'medium.com', 'forbes.com', 'cnn.com', 'bbc.com', 'nytimes.com'
        ]
        
        if any(domain.endswith(high_domain) for high_domain in high_authority_domains):
            score = 90.0
        
        # Check domain age indicators (simplified)
        if len(domain.split('.')[0]) < 5:  # Short domain names often older/premium
            score += 5
        
        return min(score, 100.0)
    
    async def _search_brand_mentions(self, brand_name: str) -> int:
        """Search for brand mentions (simplified implementation)."""
        
        try:
            # This is a simplified approach - in production, use proper APIs
            search_query = f'"{brand_name}" -site:{brand_name}.com'
            
            # For demo purposes, return a reasonable estimate
            # In production, use Google Search API, Bing API, or brand monitoring tools
            return max(10, len(brand_name) * 100)  # Simplified estimation
            
        except Exception as e:
            print(f"Error searching brand mentions: {str(e)}")
            return 10
    
    async def _estimate_domain_popularity(self, domain: str) -> float:
        """Estimate domain popularity using available indicators."""
        
        try:
            session = await self.get_session()
            
            # Check if domain is accessible and responds quickly
            async with session.get(f'https://{domain}', timeout=10) as response:
                if response.status == 200:
                    base_score = 5.0
                    
                    # Check for indicators of popularity
                    html = await response.text()
                    
                    # Look for social media presence
                    social_indicators = [
                        'facebook.com', 'twitter.com', 'linkedin.com',
                        'instagram.com', 'youtube.com'
                    ]
                    
                    social_count = sum(1 for indicator in social_indicators if indicator in html)
                    base_score += social_count * 0.5
                    
                    # Look for SSL and modern features
                    if response.url.scheme == 'https':
                        base_score += 1.0
                    
                    return min(base_score, 10.0)
                else:
                    return 2.0
                    
        except Exception as e:
            print(f"Error estimating domain popularity: {str(e)}")
            return 3.0
    
    # Helper methods for source credibility
    
    async def _analyze_citation_quality(self, external_links: List[str]) -> float:
        """Analyze quality of external citations."""
        
        if not external_links:
            return 0.0
        
        total_authority = 0
        valid_links = 0
        
        for link in external_links:
            try:
                domain = urlparse(link).netloc
                authority = await self._get_domain_authority_estimate(domain)
                total_authority += authority
                valid_links += 1
            except:
                continue
        
        if valid_links == 0:
            return 0.0
        
        # CQS = (Σ(DA of cited domain) / Number of citations) / 10
        avg_authority = total_authority / valid_links
        citation_quality_score = avg_authority / 10
        
        return min(citation_quality_score, 10.0)
    
    async def _analyze_citation_freshness(self, external_links: List[str]) -> float:
        """Analyze freshness of citations."""
        
        if not external_links:
            return 5.0  # Neutral score
        
        # Simplified freshness analysis
        # In production, would crawl each link to check publication dates
        
        # Check for indicators of fresh sources
        fresh_indicators = [
            '2024', '2023', '2022',  # Recent years
            'blog', 'news', 'press'  # Typically updated content types
        ]
        
        fresh_count = 0
        for link in external_links:
            if any(indicator in link.lower() for indicator in fresh_indicators):
                fresh_count += 1
        
        freshness_ratio = fresh_count / len(external_links) if external_links else 0
        
        # CFS = 10 - (Average age of citations in years) - simplified
        citation_freshness_score = 5.0 + (freshness_ratio * 5.0)
        
        return min(citation_freshness_score, 10.0)
    
    async def _analyze_author_expertise(self, page_data: Dict) -> float:
        """Analyze author expertise indicators."""
        
        content = page_data.get('text', '')
        html = page_data.get('html', '')
        
        if not content:
            return 5.0
        
        score = 0
        
        # Look for author bio indicators
        author_indicators = [
            'author', 'bio', 'about the author', 'written by',
            'expert', 'specialist', 'consultant', 'phd', 'md',
            'years of experience', 'published', 'award', 'recognized'
        ]
        
        content_lower = content.lower()
        author_count = sum(1 for indicator in author_indicators if indicator in content_lower)
        
        # Base score from author indicators
        score += min(author_count / 3 * 5, 5.0)
        
        # Look for credentials in HTML
        if re.search(r'phd|md|ma|mba|cpa|cfa', html, re.IGNORECASE):
            score += 2.0
        
        # Look for professional associations
        professional_indicators = [
            'association', 'institute', 'society', 'board certified',
            'licensed', 'certified', 'member of'
        ]
        
        if any(indicator in content_lower for indicator in professional_indicators):
            score += 2.0
        
        # Look for social proof
        social_proof = [
            'linkedin', 'twitter', 'speaking', 'conference',
            'published research', 'cited', 'quoted'
        ]
        
        if any(proof in content_lower for proof in social_proof):
            score += 1.0
        
        return min(score, 10.0)
    
    # Helper methods for website authoritativeness
    
    async def _analyze_topical_specialization(self, url: str) -> float:
        """Analyze topical specialization of the website."""
        
        try:
            session = await self.get_session()
            
            # Get website content for analysis
            async with session.get(url, timeout=15) as response:
                if response.status != 200:
                    return 5.0
                
                html = await response.text()
            
            # Look for specialization indicators in navigation and content
            specialization_indicators = [
                'about', 'services', 'expertise', 'specializ',
                'focus', 'dedicated', 'exclusive', 'niche'
            ]
            
            html_lower = html.lower()
            spec_count = sum(1 for indicator in specialization_indicators if indicator in html_lower)
            
            # Analyze navigation structure for topic focus
            nav_sections = re.findall(r'<nav[^>]*>(.*?)</nav>', html, re.IGNORECASE | re.DOTALL)
            
            focused_navigation = 0
            if nav_sections:
                nav_text = ' '.join(nav_sections).lower()
                # Count distinct topic areas in navigation
                topic_keywords = nav_text.split()
                unique_topics = len(set(topic_keywords))
                
                # Fewer unique topics = more specialized
                if unique_topics < 20:
                    focused_navigation = 3
                elif unique_topics < 40:
                    focused_navigation = 2
                else:
                    focused_navigation = 1
            
            specialization_score = min(spec_count / 2 + focused_navigation, 10.0)
            return specialization_score
            
        except Exception as e:
            print(f"Error analyzing topical specialization: {str(e)}")
            return 5.0
    
    async def _analyze_awards_recognition(self, url: str) -> float:
        """Analyze awards and recognition."""
        
        try:
            session = await self.get_session()
            
            async with session.get(url, timeout=15) as response:
                if response.status != 200:
                    return 5.0
                
                html = await response.text()
            
            # Look for awards and recognition indicators
            award_indicators = [
                'award', 'recognition', 'winner', 'certified', 'accredited',
                'featured in', 'as seen on', 'press', 'media', 'testimonial',
                'client', 'review', 'rating', 'star', 'badge', 'seal'
            ]
            
            html_lower = html.lower()
            award_count = sum(1 for indicator in award_indicators if indicator in html_lower)
            
            # Look for specific award/certification mentions
            prestigious_indicators = [
                'iso', 'bbb', 'google partner', 'microsoft partner',
                'certified', 'accredited', 'licensed', 'member'
            ]
            
            prestigious_count = sum(1 for indicator in prestigious_indicators if indicator in html_lower)
            
            # Combined score
            awards_score = min((award_count / 5 * 5) + (prestigious_count / 2 * 5), 10.0)
            return awards_score
            
        except Exception as e:
            print(f"Error analyzing awards and recognition: {str(e)}")
            return 5.0
    
    async def _analyze_online_reputation(self, domain: str) -> float:
        """Analyze online reputation through various signals."""
        
        # This is a simplified implementation
        # In production, would integrate with review APIs, social media APIs, etc.
        
        reputation_score = 5.0  # Neutral starting point
        
        # Check domain characteristics that indicate reputation
        if domain.endswith('.edu') or domain.endswith('.gov'):
            reputation_score = 9.0
        elif domain.endswith('.org'):
            reputation_score = 7.0
        
        # Check for well-known brands (simplified)
        well_known_domains = [
            'amazon', 'google', 'microsoft', 'apple', 'facebook',
            'wikipedia', 'github', 'stackoverflow', 'medium',
            'forbes', 'cnn', 'bbc', 'reuters', 'bloomberg'
        ]
        
        domain_name = domain.split('.')[0] if '.' in domain else domain
        if any(known in domain_name.lower() for known in well_known_domains):
            reputation_score = 9.5
        
        # Look for trust indicators in domain structure
        if 'secure' in domain or 'trust' in domain or 'certified' in domain:
            reputation_score += 1.0
        
        return min(reputation_score, 10.0)
    
    async def close_session(self):
        """Close the aiohttp session."""
        if self.session:
            await self.session.close()
            self.session = None
    
    def __del__(self):
        """Cleanup on destruction."""
        if self.session and not self.session.closed:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self.close_session())
            except:
                pass
