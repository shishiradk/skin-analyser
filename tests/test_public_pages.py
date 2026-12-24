from html.parser import HTMLParser
import pytest


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.h1_count=0
        self.ids=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='a' and attrs.get('href','').startswith('/'):
            self.links.append(attrs['href'])
        if tag=='h1':self.h1_count+=1
        if 'id' in attrs:self.ids.append(attrs['id'])


@pytest.mark.parametrize('path',['/','/scan','/how-it-works','/faq','/privacy','/terms','/app'])
def test_public_pages_have_real_navigation_and_unique_structure(make_client,path):
    c=make_client()
    response=c.get(path)
    assert response.status_code==200
    parser=PageLinks();parser.feed(response.text)
    assert parser.h1_count==1
    assert len(parser.ids)==len(set(parser.ids))
    assert {'/','/scan','/how-it-works','/faq','/privacy'}.issubset(parser.links)
    for href in set(parser.links):
        assert c.get(href).status_code==200,href


def test_homepage_and_scanner_have_distinct_purposes(make_client):
    c=make_client()
    home=c.get('/').text
    scan=c.get('/scan').text
    assert 'hero-portrait-v2.webp' in home and 'not a scan result' in home
    assert 'A little more understanding.' not in home
    assert 'Your skin is more than a score.' not in home
    assert 'We help you understand what a photo can' not in home
    assert 'id="video"' not in home
    assert 'id="capture-overlay"' in scan and 'cameraGuide.canCapture' in scan
    assert 'home-hero' not in scan
    assert c.get('/limitations').status_code==404


def test_website_toggle_disables_all_public_pages(make_client):
    c=make_client({'UI_ENABLED':'0'})
    for path in ['/','/scan','/how-it-works','/faq','/privacy','/terms','/app']:
        assert c.get(path).status_code==404
    assert c.get('/health').status_code==200
