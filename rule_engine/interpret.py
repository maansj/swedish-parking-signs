# Convert a stack of detected items into structured parking rule
# Input: list of items in stack, each item: {'type':'main'/'supp','label':..., 'ocr_text':..., 'box':[...]}
def interpret_stack(items):
    # find main (first main-type from top)
    main = None
    for it in items:
        if it.get('role') == 'main' or it.get('type')=='main':
            main = it
            break
    if main is None:
        return None
    rule = {'main_sign': main.get('label'), 'arrows':[], 'time_ranges':[], 'duration_limit':None, 'exceptions':[]}
    # parse supplements below main
    for it in items:
        if it is main: continue
        txt = (it.get('ocr_text') or '').lower()
        # simple heuristics:
        from ocr.parse_text import parse_time_ranges, parse_duration, parse_arrow
        trs = parse_time_ranges(txt)
        if trs: rule['time_ranges'].extend(trs)
        d = parse_duration(txt)
        if d: rule['duration_limit'] = d
        a = parse_arrow(txt)
        if a: rule['arrows'].append(a)
        # anything else treat as exception text
        if not (trs or d or a):
            if txt.strip():
                rule['exceptions'].append(txt.strip())
    return rule
