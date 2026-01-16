"""
NLP Processor - Handles natural language processing tasks for content analysis.
"""

import re
import asyncio
from typing import Dict, List, Optional, Any, Tuple
from collections import Counter, defaultdict
import math

try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    import spacy
    # Try to load the English model
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except (ImportError, OSError):
    nlp = None
    SPACY_AVAILABLE = False

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False


class NLPProcessor:
    """Advanced NLP processor for content analysis and keyword extraction."""
    
    def __init__(self):
        """Initialize the NLP processor."""
        self.stemmer = None
        self.stop_words = set()
        
        if NLTK_AVAILABLE:
            try:
                # Download required NLTK data
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                nltk.download('averaged_perceptron_tagger', quiet=True)
                nltk.download('wordnet', quiet=True)
                
                from nltk.stem import PorterStemmer
                from nltk.corpus import stopwords
                
                self.stemmer = PorterStemmer()
                self.stop_words = set(stopwords.words('english'))
            except Exception as e:
                print(f"NLTK initialization failed: {e}")
                pass
        
        # Default stop words if NLTK not available
        if not self.stop_words:
            self.stop_words = {
                'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
                'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
                'to', 'was', 'will', 'with', 'would', 'you', 'your', 'this',
                'they', 'we', 'have', 'had', 'what', 'where', 'when', 'why',
                'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most',
                'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
                'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
                'just', 'don', 'should', 'now'
            }
    
    async def extract_topics(self, content: str, num_topics: int = 10) -> List[str]:
        """Extract main topics from content."""
        
        if not content:
            return []
        
        # Use different extraction methods based on available libraries
        if YAKE_AVAILABLE:
            return await self._extract_topics_yake(content, num_topics)
        elif SPACY_AVAILABLE:
            return await self._extract_topics_spacy(content, num_topics)
        else:
            return await self._extract_topics_simple(content, num_topics)
    
    async def generate_lsi_keywords(self, target_keywords: List[str]) -> List[str]:
        """Generate LSI (Latent Semantic Indexing) keywords."""
        
        if not target_keywords:
            return []
        
        # Simple LSI keyword generation using word associations
        lsi_keywords = []
        
        # Common word associations for different domains
        word_associations = {
            'marketing': ['digital', 'strategy', 'advertising', 'brand', 'campaign', 'roi', 'conversion'],
            'business': ['strategy', 'growth', 'revenue', 'profit', 'management', 'leadership', 'innovation'],
            'technology': ['software', 'development', 'programming', 'digital', 'innovation', 'automation'],
            'health': ['wellness', 'medicine', 'treatment', 'diagnosis', 'prevention', 'care', 'therapy'],
            'education': ['learning', 'teaching', 'training', 'knowledge', 'skills', 'curriculum', 'academic'],
            'finance': ['investment', 'money', 'banking', 'credit', 'loan', 'savings', 'financial'],
            'real estate': ['property', 'house', 'home', 'buying', 'selling', 'market', 'investment'],
            'travel': ['vacation', 'tourism', 'destination', 'booking', 'hotel', 'flight', 'adventure']
        }
        
        for keyword in target_keywords:
            keyword_lower = keyword.lower()
            
            # Find related words
            for domain, related_words in word_associations.items():
                if any(word in keyword_lower for word in [domain] + related_words):
                    lsi_keywords.extend(related_words)
            
            # Add morphological variations
            lsi_keywords.extend(self._generate_morphological_variations(keyword))
        
        # Remove duplicates and original keywords
        lsi_keywords = list(set(lsi_keywords))
        lsi_keywords = [kw for kw in lsi_keywords if kw.lower() not in [tk.lower() for tk in target_keywords]]
        
        return lsi_keywords[:20]  # Return top 20 LSI keywords
    
    async def analyze_sentiment(self, content: str) -> Dict[str, float]:
        """Analyze sentiment of content."""
        
        if not content:
            return {'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
        
        # Simple sentiment analysis using word lists
        positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'best', 'better', 'awesome', 'outstanding', 'perfect', 'love',
            'like', 'enjoy', 'happy', 'satisfied', 'pleased', 'delighted'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'worse',
            'hate', 'dislike', 'angry', 'frustrated', 'disappointed',
            'poor', 'wrong', 'failed', 'problem', 'issue', 'difficulty'
        }
        
        words = self._tokenize_simple(content.lower())
        
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        total_words = len(words)
        
        if total_words == 0:
            return {'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
        
        positive_score = positive_count / total_words
        negative_score = negative_count / total_words
        neutral_score = 1.0 - positive_score - negative_score
        
        return {
            'positive': positive_score,
            'negative': negative_score,
            'neutral': max(neutral_score, 0.0)
        }
    
    async def extract_entities(self, content: str) -> List[Dict[str, str]]:
        """Extract named entities from content."""
        
        if not content:
            return []
        
        if SPACY_AVAILABLE and nlp:
            return await self._extract_entities_spacy(content)
        else:
            return await self._extract_entities_simple(content)
    
    async def calculate_readability_metrics(self, content: str) -> Dict[str, float]:
        """Calculate various readability metrics."""
        
        if not content:
            return {}
        
        # Basic readability calculations
        sentences = self._split_sentences(content)
        words = self._tokenize_simple(content)
        syllables = sum(self._count_syllables(word) for word in words)
        
        if not sentences or not words:
            return {}
        
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = syllables / len(words)
        
        # Flesch Reading Ease (approximation)
        flesch_score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        flesch_score = max(0, min(100, flesch_score))
        
        # Automated Readability Index (approximation)
        ari_score = 4.71 * (len(''.join(words)) / len(words)) + 0.5 * avg_sentence_length - 21.43
        
        return {
            'flesch_reading_ease': flesch_score,
            'automated_readability_index': max(1, ari_score),
            'average_sentence_length': avg_sentence_length,
            'average_syllables_per_word': avg_syllables_per_word,
            'total_sentences': len(sentences),
            'total_words': len(words),
            'total_syllables': syllables
        }
    
    # Helper methods
    
    async def _extract_topics_yake(self, content: str, num_topics: int) -> List[str]:
        """Extract topics using YAKE keyword extractor."""
        
        try:
            kw_extractor = yake.KeywordExtractor(
                lan="en",
                n=3,  # n-gram size
                dedupLim=0.7,
                top=num_topics
            )
            
            keywords = kw_extractor.extract_keywords(content)
            return [kw[1] for kw in keywords]
            
        except Exception as e:
            print(f"Error using YAKE extractor: {str(e)}")
            return await self._extract_topics_simple(content, num_topics)
    
    async def _extract_topics_spacy(self, content: str, num_topics: int) -> List[str]:
        """Extract topics using spaCy."""
        
        try:
            doc = nlp(content)
            
            # Extract noun phrases and entities
            topics = []
            
            # Add named entities
            for ent in doc.ents:
                if ent.label_ in ['ORG', 'PRODUCT', 'EVENT', 'WORK_OF_ART', 'LAW']:
                    topics.append(ent.text.lower())
            
            # Add significant noun phrases
            for chunk in doc.noun_chunks:
                if len(chunk.text.split()) <= 3:  # Limit to 3 words
                    topics.append(chunk.text.lower())
            
            # Count frequency and return top topics
            topic_counts = Counter(topics)
            return [topic for topic, count in topic_counts.most_common(num_topics)]
            
        except Exception as e:
            print(f"Error using spaCy extractor: {str(e)}")
            return await self._extract_topics_simple(content, num_topics)
    
    async def _extract_topics_simple(self, content: str, num_topics: int) -> List[str]:
        """Simple topic extraction using frequency analysis."""
        
        # Tokenize and clean
        words = self._tokenize_simple(content.lower())
        words = [word for word in words if word not in self.stop_words and len(word) > 3]
        
        # Count frequencies
        word_counts = Counter(words)
        
        # Extract noun phrases using simple patterns
        phrases = self._extract_noun_phrases_simple(content)
        phrase_counts = Counter(phrases)
        
        # Combine words and phrases
        all_topics = {}
        
        # Add individual words with their counts
        for word, count in word_counts.most_common(num_topics):
            all_topics[word] = count
        
        # Add phrases with higher weight
        for phrase, count in phrase_counts.most_common(num_topics // 2):
            all_topics[phrase] = count * 2  # Give phrases higher weight
        
        # Sort by score and return top topics
        sorted_topics = sorted(all_topics.items(), key=lambda x: x[1], reverse=True)
        return [topic for topic, score in sorted_topics[:num_topics]]
    
    def _extract_noun_phrases_simple(self, content: str) -> List[str]:
        """Extract simple noun phrases using patterns."""
        
        # Simple patterns for noun phrases
        patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # Proper noun phrases
            r'\b[a-z]+ [a-z]+ing\b',  # Adjective + gerund
            r'\b[a-z]+ed [a-z]+\b',  # Past participle + noun
        ]
        
        phrases = []
        for pattern in patterns:
            matches = re.findall(pattern, content)
            phrases.extend([match.lower() for match in matches])
        
        return phrases
    
    def _generate_morphological_variations(self, keyword: str) -> List[str]:
        """Generate morphological variations of a keyword."""
        
        variations = []
        
        # Plural/singular variations
        if keyword.endswith('s'):
            variations.append(keyword[:-1])  # Remove 's'
        else:
            variations.append(keyword + 's')  # Add 's'
        
        # Verb variations
        if keyword.endswith('ing'):
            base = keyword[:-3]
            variations.extend([base, base + 'ed', base + 'er'])
        elif keyword.endswith('ed'):
            base = keyword[:-2]
            variations.extend([base, base + 'ing', base + 'er'])
        else:
            variations.extend([keyword + 'ing', keyword + 'ed'])
        
        # Adjective/adverb variations
        if keyword.endswith('ly'):
            variations.append(keyword[:-2])  # Remove 'ly'
        else:
            variations.append(keyword + 'ly')
        
        # Remove invalid variations
        variations = [v for v in variations if len(v) > 2]
        
        return variations
    
    async def _extract_entities_spacy(self, content: str) -> List[Dict[str, str]]:
        """Extract entities using spaCy."""
        
        try:
            doc = nlp(content)
            entities = []
            
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'description': spacy.explain(ent.label_) or ent.label_
                })
            
            return entities
            
        except Exception as e:
            print(f"Error extracting entities with spaCy: {str(e)}")
            return await self._extract_entities_simple(content)
    
    async def _extract_entities_simple(self, content: str) -> List[Dict[str, str]]:
        """Simple entity extraction using patterns."""
        
        entities = []
        
        # Extract email addresses
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, content)
        for email in emails:
            entities.append({'text': email, 'label': 'EMAIL', 'description': 'Email address'})
        
        # Extract URLs
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]*'
        urls = re.findall(url_pattern, content)
        for url in urls:
            entities.append({'text': url, 'label': 'URL', 'description': 'Web URL'})
        
        # Extract dates (simple pattern)
        date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\w+\s+\d{1,2},?\s+\d{4}\b'
        dates = re.findall(date_pattern, content)
        for date in dates:
            entities.append({'text': date, 'label': 'DATE', 'description': 'Date'})
        
        # Extract money amounts
        money_pattern = r'\$\d+(?:,\d{3})*(?:\.\d{2})?'
        money = re.findall(money_pattern, content)
        for amount in money:
            entities.append({'text': amount, 'label': 'MONEY', 'description': 'Money amount'})
        
        # Extract percentages
        percent_pattern = r'\d+(?:\.\d+)?%'
        percentages = re.findall(percent_pattern, content)
        for percent in percentages:
            entities.append({'text': percent, 'label': 'PERCENT', 'description': 'Percentage'})
        
        return entities
    
    def _tokenize_simple(self, text: str) -> List[str]:
        """Simple tokenization."""
        
        if NLTK_AVAILABLE:
            try:
                from nltk.tokenize import word_tokenize
                return word_tokenize(text)
            except Exception as e:
                print(f"NLTK tokenization failed: {e}")
                pass
        
        # Fallback tokenization
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        
        if NLTK_AVAILABLE:
            try:
                from nltk.tokenize import sent_tokenize
                return sent_tokenize(text)
            except Exception as e:
                print(f"NLTK sentence tokenization failed: {e}")
                pass
        
        # Fallback sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _count_syllables(self, word: str) -> int:
        """Count syllables in a word (approximation)."""
        
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                syllable_count += 1
            prev_was_vowel = is_vowel
        
        # Handle silent 'e'
        if word.endswith('e'):
            syllable_count -= 1
        
        # Every word has at least one syllable
        return max(1, syllable_count)
