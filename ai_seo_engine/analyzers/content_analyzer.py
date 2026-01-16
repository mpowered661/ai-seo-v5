"""
Content Analyzer - Handles content quality, semantic relevance, and conversational tone analysis.
"""

import re
import math
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from collections import Counter
import asyncio

try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except (ImportError, OSError):
    nlp = None

from ..utils.nlp_processor import NLPProcessor


class ContentAnalyzer:
    """Analyzes content quality, relevance, and tone for AI SEO optimization."""
    
    def __init__(self):
        """Initialize the content analyzer."""
        self.nlp_processor = NLPProcessor()
        
        # Download required NLTK data if available
        if NLTK_AVAILABLE:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
    
    async def analyze_semantic_relevance(self, page_data: Dict, target_keywords: List[str] = None) -> float:
        """
        Analyze semantic relevance and intent alignment.
        
        Based on scoring algorithm:
        - Topic Coverage Score (TCS): (Subtopics covered / Total relevant subtopics) * 10
        - LSI Keyword Score (LKS): (LSI keywords / Total words) * 1000 (capped at 10)
        - Intent Fulfillment Score (IFS): Qualitative score (0-10)
        - Q&A Score (QAS): Number of Q&A pairs / 2 (capped at 10)
        """
        
        content = page_data.get('text', '')
        title = page_data.get('title', '')
        
        if not content:
            return 0.0
        
        # Calculate individual components
        topic_coverage = await self._calculate_topic_coverage(content, target_keywords)
        lsi_score = await self._calculate_lsi_keyword_score(content, target_keywords)
        intent_score = await self._calculate_intent_fulfillment(content, title, target_keywords)
        qa_score = await self._calculate_qa_score(content)
        
        # Weighted combination: TCS(40%) + LKS(25%) + IFS(25%) + QAS(10%)
        semantic_score = (
            topic_coverage * 0.40 +
            lsi_score * 0.25 +
            intent_score * 0.25 +
            qa_score * 0.10
        )
        
        return min(semantic_score, 10.0)
    
    async def analyze_content_depth(self, page_data: Dict) -> float:
        """
        Analyze content depth and comprehensiveness.
        
        Based on scoring algorithm:
        - Content Depth Score (CDS): Based on word count and topic clusters
        - Pillar Page & Cluster Score (PPCS): Internal linking structure
        """
        
        content = page_data.get('text', '')
        headings = page_data.get('headings', [])
        internal_links = page_data.get('internal_links', [])
        
        if not content:
            return 0.0
        
        # Word count analysis
        word_count = len(content.split())
        word_score = min(word_count / 2000 * 10, 10.0)  # Optimal around 2000+ words
        
        # Content structure analysis
        structure_score = self._analyze_content_structure(headings, content)
        
        # Topic comprehensiveness
        comprehensiveness = self._analyze_topic_comprehensiveness(content, headings)
        
        # Internal linking strength
        linking_score = min(len(internal_links) / 10 * 10, 10.0)  # 10+ internal links ideal
        
        # Weighted combination
        depth_score = (
            word_score * 0.40 +
            structure_score * 0.25 +
            comprehensiveness * 0.25 +
            linking_score * 0.10
        )
        
        return min(depth_score, 10.0)
    
    async def analyze_content_freshness(self, page_data: Dict) -> float:
        """
        Analyze content freshness and timeliness.
        
        Based on scoring algorithm:
        - Freshness Score (FS): Based on publication/update date
        - Update Frequency Score (UFS): How often content is updated
        """
        
        # Try to extract publication/update date
        pub_date = self._extract_publication_date(page_data)
        
        if not pub_date:
            # If no date found, look for date indicators in content
            content = page_data.get('text', '')
            pub_date = self._extract_date_from_content(content)
        
        if not pub_date:
            return 5.0  # Neutral score if no date found
        
        # Calculate age in days
        age_days = (datetime.now() - pub_date).days
        
        # Freshness scoring
        if age_days <= 30:
            freshness_score = 10.0
        elif age_days <= 90:
            freshness_score = 8.0
        elif age_days <= 180:
            freshness_score = 6.0
        elif age_days <= 365:
            freshness_score = 4.0
        else:
            freshness_score = max(2.0, 10.0 - (age_days / 365))
        
        # Check for fresh data indicators
        content = page_data.get('text', '')
        fresh_data_score = self._analyze_fresh_data_indicators(content)
        
        # Combine scores
        total_freshness = (freshness_score * 0.7) + (fresh_data_score * 0.3)
        
        return min(total_freshness, 10.0)
    
    async def analyze_research_backing(self, page_data: Dict) -> float:
        """
        Analyze research-backed content quality.
        
        Based on scoring algorithm:
        - Data & Statistics Score (DSS): Number of data points
        - Original Research Score (ORS): Quality of cited research
        """
        
        content = page_data.get('text', '')
        external_links = page_data.get('external_links', [])
        
        if not content:
            return 0.0
        
        # Analyze data and statistics
        stats_score = self._analyze_statistics_content(content)
        
        # Analyze research citations
        research_score = self._analyze_research_citations(external_links)
        
        # Look for original research indicators
        original_research_score = self._analyze_original_research(content)
        
        # Weighted combination
        research_backing = (
            stats_score * 0.40 +
            research_score * 0.40 +
            original_research_score * 0.20
        )
        
        return min(research_backing, 10.0)
    
    async def analyze_conversational_tone(self, page_data: Dict) -> float:
        """
        Analyze conversational and natural language tone.
        
        Based on scoring algorithm:
        - Conversational Tone Score (CTS): Based on personal pronouns, contractions, etc.
        """
        
        content = page_data.get('text', '')
        
        if not content:
            return 0.0
        
        # Analyze conversational indicators
        contractions_score = self._analyze_contractions(content)
        personal_pronouns_score = self._analyze_personal_pronouns(content)
        question_score = self._analyze_questions(content)
        sentence_length_score = self._analyze_sentence_length(content)
        active_voice_score = self._analyze_active_voice(content)
        
        # Weighted combination
        conversational_score = (
            contractions_score * 0.20 +
            personal_pronouns_score * 0.20 +
            question_score * 0.20 +
            sentence_length_score * 0.20 +
            active_voice_score * 0.20
        )
        
        return min(conversational_score, 10.0)
    
    # Helper methods
    
    async def _calculate_topic_coverage(self, content: str, target_keywords: List[str] = None) -> float:
        """Calculate how comprehensively the content covers the topic."""
        
        if not target_keywords:
            # Use automated topic extraction if no keywords provided
            topics = await self.nlp_processor.extract_topics(content)
            if not topics:
                return 5.0  # Neutral score
            
            # Estimate coverage based on topic diversity
            return min(len(topics) / 5 * 10, 10.0)  # 5+ topics = max score
        
        # Calculate coverage based on target keywords
        content_lower = content.lower()
        covered_keywords = sum(1 for keyword in target_keywords if keyword.lower() in content_lower)
        
        if not target_keywords:
            return 5.0
        
        coverage_ratio = covered_keywords / len(target_keywords)
        return coverage_ratio * 10
    
    async def _calculate_lsi_keyword_score(self, content: str, target_keywords: List[str] = None) -> float:
        """Calculate LSI keyword density score."""
        
        if not target_keywords:
            return 5.0  # Neutral score if no keywords
        
        # Generate LSI keywords (simplified approach)
        lsi_keywords = await self.nlp_processor.generate_lsi_keywords(target_keywords)
        
        if not lsi_keywords:
            return 5.0
        
        content_lower = content.lower()
        word_count = len(content.split())
        
        lsi_count = sum(content_lower.count(keyword.lower()) for keyword in lsi_keywords)
        
        if word_count == 0:
            return 0.0
        
        # LSI density calculation
        lsi_density = (lsi_count / word_count) * 1000
        return min(lsi_density, 10.0)
    
    async def _calculate_intent_fulfillment(self, content: str, title: str, target_keywords: List[str] = None) -> float:
        """Calculate how well content fulfills user intent."""
        
        # Simplified intent analysis
        content_combined = f"{title} {content}".lower()
        
        # Check for different intent signals
        informational_signals = ['what', 'how', 'why', 'guide', 'tutorial', 'learn', 'understand']
        transactional_signals = ['buy', 'price', 'cost', 'purchase', 'order', 'shop']
        navigational_signals = ['contact', 'about', 'location', 'address', 'phone']
        
        informational_score = sum(1 for signal in informational_signals if signal in content_combined)
        transactional_score = sum(1 for signal in transactional_signals if signal in content_combined)
        navigational_score = sum(1 for signal in navigational_signals if signal in content_combined)
        
        # Determine primary intent and score accordingly
        max_intent = max(informational_score, transactional_score, navigational_score)
        
        if max_intent == 0:
            return 5.0  # Neutral if no clear intent
        
        # Score based on intent clarity and fulfillment
        return min(max_intent / 3 * 10, 10.0)
    
    async def _calculate_qa_score(self, content: str) -> float:
        """Calculate Q&A content score."""
        
        # Look for question patterns
        question_patterns = [
            r'\?',  # Direct questions
            r'Q:',  # Q&A format
            r'Question:',
            r'FAQ',
            r'Frequently Asked'
        ]
        
        qa_count = 0
        for pattern in question_patterns:
            qa_count += len(re.findall(pattern, content, re.IGNORECASE))
        
        # Q&A Score: Number of Q&A pairs / 2 (capped at 10)
        qa_score = min(qa_count / 2, 10.0)
        return qa_score
    
    def _analyze_content_structure(self, headings: List[str], content: str) -> float:
        """Analyze content structure quality."""
        
        if not headings:
            return 2.0  # Poor structure without headings
        
        # Check heading hierarchy
        h1_count = sum(1 for h in headings if h.startswith('H1'))
        h2_count = sum(1 for h in headings if h.startswith('H2'))
        h3_count = sum(1 for h in headings if h.startswith('H3'))
        
        # Ideal structure: 1 H1, multiple H2s, some H3s
        structure_score = 0
        
        if h1_count == 1:
            structure_score += 3
        elif h1_count > 1:
            structure_score += 1
        
        if h2_count >= 3:
            structure_score += 4
        elif h2_count >= 1:
            structure_score += 2
        
        if h3_count > 0:
            structure_score += 3
        
        return min(structure_score, 10.0)
    
    def _analyze_topic_comprehensiveness(self, content: str, headings: List[str]) -> float:
        """Analyze how comprehensively the topic is covered."""
        
        # Simple comprehensiveness based on content sections
        word_count = len(content.split())
        heading_count = len(headings)
        
        if word_count < 500:
            return 2.0
        elif word_count < 1000:
            return 4.0
        elif word_count < 2000:
            return 6.0
        else:
            base_score = 8.0
        
        # Bonus for good heading structure
        if heading_count >= 5:
            base_score += 2.0
        elif heading_count >= 3:
            base_score += 1.0
        
        return min(base_score, 10.0)
    
    def _extract_publication_date(self, page_data: Dict) -> Optional[datetime]:
        """Extract publication date from page metadata."""
        
        # Check meta tags
        meta_tags = page_data.get('meta_tags', {})
        
        date_fields = [
            'article:published_time',
            'article:modified_time',
            'og:updated_time',
            'datePublished',
            'dateModified'
        ]
        
        for field in date_fields:
            if field in meta_tags:
                try:
                    # Try to parse various date formats
                    date_str = meta_tags[field]
                    return self._parse_date_string(date_str)
                except:
                    continue
        
        return None
    
    def _extract_date_from_content(self, content: str) -> Optional[datetime]:
        """Extract date from content using regex patterns."""
        
        # Common date patterns
        date_patterns = [
            r'Published:?\s*(\w+\s+\d{1,2},?\s+\d{4})',
            r'Updated:?\s*(\w+\s+\d{1,2},?\s+\d{4})',
            r'(\w+\s+\d{1,2},?\s+\d{4})',
            r'(\d{1,2}/\d{1,2}/\d{4})',
            r'(\d{4}-\d{2}-\d{2})'
        ]
        
        for pattern in date_patterns:
            matches = re.findall(pattern, content)
            if matches:
                try:
                    return self._parse_date_string(matches[0])
                except:
                    continue
        
        return None
    
    def _parse_date_string(self, date_str: str) -> datetime:
        """Parse various date string formats."""
        
        import dateutil.parser
        try:
            return dateutil.parser.parse(date_str)
        except:
            # Fallback to manual parsing
            pass
        
        # Try common formats
        formats = [
            '%B %d, %Y',
            '%b %d, %Y',
            '%m/%d/%Y',
            '%Y-%m-%d',
            '%Y-%m-%dT%H:%M:%S'
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except:
                continue
        
        raise ValueError(f"Unable to parse date: {date_str}")
    
    def _analyze_fresh_data_indicators(self, content: str) -> float:
        """Analyze content for fresh data indicators."""
        
        current_year = datetime.now().year
        fresh_indicators = [
            str(current_year),
            str(current_year - 1),
            'recent',
            'latest',
            'updated',
            'current',
            'new study',
            'recent research'
        ]
        
        content_lower = content.lower()
        fresh_count = sum(1 for indicator in fresh_indicators if indicator in content_lower)
        
        return min(fresh_count / 3 * 10, 10.0)
    
    def _analyze_statistics_content(self, content: str) -> float:
        """Analyze statistical content."""
        
        # Look for statistical indicators
        stat_patterns = [
            r'\d+%',  # Percentages
            r'\$\d+',  # Dollar amounts
            r'\d+\.\d+',  # Decimal numbers
            r'\d+,\d+',  # Large numbers with commas
            r'according to',
            r'study shows',
            r'research indicates',
            r'statistics',
            r'data shows'
        ]
        
        stat_count = 0
        for pattern in stat_patterns:
            stat_count += len(re.findall(pattern, content, re.IGNORECASE))
        
        return min(stat_count / 5 * 10, 10.0)
    
    def _analyze_research_citations(self, external_links: List[str]) -> float:
        """Analyze quality of research citations."""
        
        if not external_links:
            return 0.0
        
        high_authority_domains = [
            '.edu', '.gov', '.org',
            'nih.gov', 'pubmed', 'scholar.google',
            'researchgate', 'academia.edu',
            'nature.com', 'science.org'
        ]
        
        authority_count = 0
        for link in external_links:
            if any(domain in link.lower() for domain in high_authority_domains):
                authority_count += 1
        
        if len(external_links) == 0:
            return 0.0
        
        authority_ratio = authority_count / len(external_links)
        return authority_ratio * 10
    
    def _analyze_original_research(self, content: str) -> float:
        """Analyze indicators of original research."""
        
        research_indicators = [
            'our study',
            'our research',
            'we surveyed',
            'we analyzed',
            'our data',
            'methodology',
            'survey results',
            'exclusive data'
        ]
        
        content_lower = content.lower()
        research_count = sum(1 for indicator in research_indicators if indicator in content_lower)
        
        return min(research_count / 2 * 10, 10.0)
    
    def _analyze_contractions(self, content: str) -> float:
        """Analyze use of contractions for conversational tone."""
        
        contractions = [
            "don't", "won't", "can't", "shouldn't", "wouldn't",
            "isn't", "aren't", "wasn't", "weren't", "haven't",
            "hasn't", "hadn't", "you're", "we're", "they're",
            "it's", "that's", "what's", "here's", "there's"
        ]
        
        content_lower = content.lower()
        contraction_count = sum(1 for contraction in contractions if contraction in content_lower)
        word_count = len(content.split())
        
        if word_count == 0:
            return 0.0
        
        contraction_ratio = contraction_count / word_count * 100
        return min(contraction_ratio * 2, 10.0)  # 5% contractions = max score
    
    def _analyze_personal_pronouns(self, content: str) -> float:
        """Analyze use of personal pronouns."""
        
        pronouns = ['you', 'your', 'we', 'our', 'us', 'i', 'my']
        
        content_lower = content.lower()
        words = content_lower.split()
        pronoun_count = sum(1 for word in words if word in pronouns)
        
        if len(words) == 0:
            return 0.0
        
        pronoun_ratio = pronoun_count / len(words) * 100
        return min(pronoun_ratio, 10.0)
    
    def _analyze_questions(self, content: str) -> float:
        """Analyze use of questions."""
        
        question_count = content.count('?')
        sentence_count = len(re.split(r'[.!?]', content))
        
        if sentence_count == 0:
            return 0.0
        
        question_ratio = question_count / sentence_count * 100
        return min(question_ratio * 2, 10.0)  # 5% questions = max score
    
    def _analyze_sentence_length(self, content: str) -> float:
        """Analyze average sentence length for readability."""
        
        sentences = re.split(r'[.!?]', content)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.0
        
        total_words = sum(len(sentence.split()) for sentence in sentences)
        avg_length = total_words / len(sentences)
        
        # Optimal range: 15-20 words per sentence
        if 15 <= avg_length <= 20:
            return 10.0
        elif 10 <= avg_length < 15 or 20 < avg_length <= 25:
            return 7.0
        elif 8 <= avg_length < 10 or 25 < avg_length <= 30:
            return 5.0
        else:
            return 3.0
    
    def _analyze_active_voice(self, content: str) -> float:
        """Analyze use of active voice."""
        
        # Simple active voice detection (passive voice indicators)
        passive_indicators = [
            'was', 'were', 'been', 'being',
            'is being', 'was being', 'will be',
            'has been', 'have been', 'had been'
        ]
        
        content_lower = content.lower()
        words = content_lower.split()
        passive_count = sum(1 for indicator in passive_indicators if indicator in content_lower)
        
        if len(words) == 0:
            return 5.0  # Neutral
        
        # Estimate active voice percentage (inverse of passive)
        passive_ratio = passive_count / len(words) * 100
        active_ratio = max(0, 100 - passive_ratio * 10)  # Amplify passive penalty
        
        return min(active_ratio / 10, 10.0)
