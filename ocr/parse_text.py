import re

def parse_time_ranges(text):
    # find patterns like 9-18, 09-18, 9–18, 09–18, 9-18/10 etc.
    text = text.replace('\u2013','-').replace('\u2014','-')
    m = re.findall(r'(\d{1,2})\s*[-–]\s*(\d{1,2})', text)
    ranges = []
    for a,b in m:
        try:
            ranges.append((int(a), int(b)))
        except:
            pass
    return ranges

def parse_duration(text):
    # finds '2h', '2 tim', '2 timmar'
    m = re.search(r'(\d+)\s*(h|tim|timmar)', text.lower())
    if m:
        return int(m.group(1))
    return None

def parse_arrow(text):
    # detect arrows characters or words
    text = text.lower()
    if '->' in text or '→' in text or 'höger' in text:
        return 'right'
    if '<-' in text or '←' in text or 'vänster' in text:
        return 'left'
    if 'båda' in text or 'both' in text:
        return 'both'
    return None
