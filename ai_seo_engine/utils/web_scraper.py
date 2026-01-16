"""
Web Scraper - Handles web scraping and content extraction.
"""

import asyncio
import aiohttp
from bs4 import BeautifulSoup
import re
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse
import time


class WebScraper:
    """Advanced web scraper for extracting content and metadata."""
    
    def __init__(self):
        """Initialize the web scraper."""
        self.session = None
        self.user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        )
    
    async def get_session(self):
        """Get or create aiohttp session."""
        if self.session is None:
            headers = {
                'User-Agent': self.user_agent,
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
            }
            self.session = aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=30))
        return self.session
    
    async def scrape_page(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Scrape a webpage and extract comprehensive data.
        
        Returns:
            Dictionary containing:
            - html: Raw HTML content
            - text: Cleaned text content
            - title: Page title
            - meta_tags: Meta tag information
            - headings: List of headings with levels
            - links: Internal and external links
            - images: Image information
            - structured_data: JSON-LD and other structured data
        """
        
        try:
            session = await self.get_session()
            
            async with session.get(url) as response:
                if response.status != 200:
                    print(f"Failed to fetch {url}: HTTP {response.status}")
                    return None
                
                html = await response.text()
                
                # Parse with BeautifulSoup
                soup = BeautifulSoup(html, 'html.parser')
                
                # Extract comprehensive data
                page_data = {
                    'url': url,
                    'html': html,
                    'text': self._extract_text(soup),
                    'title': self._extract_title(soup),
                    'meta_tags': self._extract_meta_tags(soup),
                    'headings': self._extract_headings(soup),
                    'internal_links': self._extract_internal_links(soup, url),
                    'external_links': self._extract_external_links(soup, url),
                    'images': self._extract_images(soup, url),
                    'structured_data': self._extract_structured_data(soup),
                    'scripts': self._extract_scripts(soup),
                    'styles': self._extract_styles(soup),
                    'forms': self._extract_forms(soup),
                    'tables': self._extract_tables(soup),
                    'lists': self._extract_lists(soup),
                    'content_stats': self._calculate_content_stats(soup)
                }
                
                return page_data
                
        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return None
    
    def _extract_text(self, soup: BeautifulSoup) -> str:
        """Extract clean text content from HTML."""
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "header", "footer", "aside"]):
            script.decompose()
        
        # Get text and clean it
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        
        title_tag = soup.find('title')
        return title_tag.get_text().strip() if title_tag else ""
    
    def _extract_meta_tags(self, soup: BeautifulSoup) -> Dict[str, str]:
        """Extract meta tag information."""
        
        meta_tags = {}
        
        # Get all meta tags
        for meta in soup.find_all('meta'):
            if meta.get('name'):
                meta_tags[meta.get('name')] = meta.get('content', '')
            elif meta.get('property'):
                meta_tags[meta.get('property')] = meta.get('content', '')
            elif meta.get('http-equiv'):
                meta_tags[meta.get('http-equiv')] = meta.get('content', '')
        
        return meta_tags
    
    def _extract_headings(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Extract headings with their levels and text."""
        
        headings = []
        
        for level in range(1, 7):  # H1 to H6
            for heading in soup.find_all(f'h{level}'):
                headings.append({
                    'level': f'H{level}',
                    'text': heading.get_text().strip(),
                    'id': heading.get('id', ''),
                    'class': ' '.join(heading.get('class', []))
                })
        
        return headings
    
    def _extract_internal_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract internal links."""
        
        internal_links = []
        base_domain = urlparse(base_url).netloc
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            
            # Convert relative URLs to absolute
            absolute_url = urljoin(base_url, href)
            link_domain = urlparse(absolute_url).netloc
            
            # Check if it's an internal link
            if link_domain == base_domain:
                internal_links.append(absolute_url)
        
        return list(set(internal_links))  # Remove duplicates
    
    def _extract_external_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract external links."""
        
        external_links = []
        base_domain = urlparse(base_url).netloc
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            
            # Skip internal links and fragments
            if href.startswith('#') or href.startswith('mailto:') or href.startswith('tel:'):
                continue
            
            # Convert relative URLs to absolute
            absolute_url = urljoin(base_url, href)
            link_domain = urlparse(absolute_url).netloc
            
            # Check if it's an external link
            if link_domain and link_domain != base_domain:
                external_links.append(absolute_url)
        
        return list(set(external_links))  # Remove duplicates
    
    def _extract_images(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, str]]:
        """Extract image information."""
        
        images = []
        
        for img in soup.find_all('img'):
            src = img.get('src', '')
            if src:
                # Convert relative URLs to absolute
                absolute_src = urljoin(base_url, src)
                
                images.append({
                    'src': absolute_src,
                    'alt': img.get('alt', ''),
                    'title': img.get('title', ''),
                    'width': img.get('width', ''),
                    'height': img.get('height', ''),
                    'srcset': img.get('srcset', ''),
                    'sizes': img.get('sizes', '')
                })
        
        return images
    
    def _extract_structured_data(self, soup: BeautifulSoup) -> List[Dict]:
        """Extract structured data (JSON-LD, microdata, etc.)."""
        
        structured_data = []
        
        # Extract JSON-LD
        for script in soup.find_all('script', type='application/ld+json'):
            try:
                import json
                data = json.loads(script.string)
                structured_data.append({
                    'type': 'json-ld',
                    'data': data
                })
            except:
                continue
        
        # Extract microdata
        for element in soup.find_all(attrs={'itemscope': True}):
            microdata = {
                'type': 'microdata',
                'itemscope': True,
                'itemtype': element.get('itemtype', ''),
                'properties': {}
            }
            
            for prop in element.find_all(attrs={'itemprop': True}):
                prop_name = prop.get('itemprop')
                prop_value = prop.get('content') or prop.get_text().strip()
                microdata['properties'][prop_name] = prop_value
            
            if microdata['properties']:
                structured_data.append(microdata)
        
        return structured_data
    
    def _extract_scripts(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Extract script information."""
        
        scripts = []
        
        for script in soup.find_all('script'):
            scripts.append({
                'src': script.get('src', ''),
                'type': script.get('type', ''),
                'async': 'async' in script.attrs,
                'defer': 'defer' in script.attrs,
                'inline': bool(script.string and script.string.strip()),
                'content_length': len(script.string) if script.string else 0
            })
        
        return scripts
    
    def _extract_styles(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Extract stylesheet information."""
        
        styles = []
        
        # External stylesheets
        for link in soup.find_all('link', rel='stylesheet'):
            styles.append({
                'type': 'external',
                'href': link.get('href', ''),
                'media': link.get('media', ''),
                'disabled': 'disabled' in link.attrs
            })
        
        # Inline styles
        for style in soup.find_all('style'):
            styles.append({
                'type': 'inline',
                'media': style.get('media', ''),
                'content_length': len(style.string) if style.string else 0
            })
        
        return styles
    
    def _extract_forms(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        """Extract form information."""
        
        forms = []
        
        for form in soup.find_all('form'):
            form_data = {
                'action': form.get('action', ''),
                'method': form.get('method', 'get').lower(),
                'enctype': form.get('enctype', ''),
                'fields': []
            }
            
            # Extract form fields
            for field in form.find_all(['input', 'textarea', 'select']):
                field_data = {
                    'tag': field.name,
                    'type': field.get('type', ''),
                    'name': field.get('name', ''),
                    'id': field.get('id', ''),
                    'required': 'required' in field.attrs,
                    'placeholder': field.get('placeholder', '')
                }
                form_data['fields'].append(field_data)
            
            forms.append(form_data)
        
        return forms
    
    def _extract_tables(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        """Extract table information."""
        
        tables = []
        
        for table in soup.find_all('table'):
            rows = table.find_all('tr')
            
            table_data = {
                'rows': len(rows),
                'columns': 0,
                'has_header': bool(table.find('th')),
                'caption': table.find('caption').get_text().strip() if table.find('caption') else ''
            }
            
            # Count maximum columns
            max_cols = 0
            for row in rows:
                cols = len(row.find_all(['td', 'th']))
                max_cols = max(max_cols, cols)
            
            table_data['columns'] = max_cols
            tables.append(table_data)
        
        return tables
    
    def _extract_lists(self, soup: BeautifulSoup) -> List[Dict[str, Any]]:
        """Extract list information."""
        
        lists = []
        
        for list_type in ['ul', 'ol', 'dl']:
            for list_element in soup.find_all(list_type):
                if list_type in ['ul', 'ol']:
                    items = list_element.find_all('li')
                else:  # dl
                    items = list_element.find_all(['dt', 'dd'])
                
                lists.append({
                    'type': list_type,
                    'items': len(items),
                    'nested': bool(list_element.find(['ul', 'ol', 'dl']))
                })
        
        return lists
    
    def _calculate_content_stats(self, soup: BeautifulSoup) -> Dict[str, int]:
        """Calculate content statistics."""
        
        text = self._extract_text(soup)
        
        return {
            'word_count': len(text.split()),
            'character_count': len(text),
            'paragraph_count': len(soup.find_all('p')),
            'sentence_count': len(re.split(r'[.!?]+', text)),
            'heading_count': len(soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])),
            'link_count': len(soup.find_all('a')),
            'image_count': len(soup.find_all('img')),
            'video_count': len(soup.find_all('video')) + len(soup.find_all('iframe')),
            'form_count': len(soup.find_all('form')),
            'table_count': len(soup.find_all('table')),
            'list_count': len(soup.find_all(['ul', 'ol', 'dl']))
        }
    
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
